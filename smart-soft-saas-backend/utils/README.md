# Shared SmartSoft dataset utilities

All four team members should use `get_dataset_config(dataset_id)`, `load_dataset(dataset_id)`, and the shared preprocessing/scaling classes. Valid IDs are `co`, `nox`, `so2`, and `o3`. Feature lists and source markers come exclusively from `config.py`; do not duplicate them in individual model implementations.

## Load and clean

From the SmartSoft root, expose the backend directory to Python:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
```

```python
from utils.data_loader import load_dataset
from utils.preprocessing import clean_dataset

raw = load_dataset("co")
clean, quality_report = clean_dataset(raw, dataset_id="co")
```

Cleaning returns an independent DataFrame and report. It replaces configured AirQuality `-200` markers, PRSA missing markers, and numerical infinities with NaN. Valid negative temperatures and other finite measurements are preserved. It retains timestamps, station IDs, raw categorical wind direction, target values, and rows with missing targets. Numerical measurement columns must have numeric dtypes; malformed types/timestamps and missing station IDs cause explicit errors rather than silent coercion. Cleaning does not guess date formats; use the source loaders first.

Exact duplicate raw observations are removed. Conflicting measurements with the same temporal key (`timestamp` for AirQuality, `station` plus `timestamp` for PRSA) raise `ConflictingTimestampError` by default; its `.report` contains conflict counts/examples. Explicit `duplicate_policy="keep_first"` or `"keep_last"` resolves conflicts using original input order. Neither policy averages measurements. Output is sorted chronologically per station and receives a fresh index; all returned masks align with this cleaned output rather than the original raw row indices.

## Causal input repair and training-only parameters

```python
from utils.preprocessing import DatasetPreprocessor

# training_data and validation_data must be chronological partitions supplied
# by a future splitting step. They are not created by this module.
preprocessor = DatasetPreprocessor(
    "co",
    forward_fill_limit=3,
    median_fallback=False,
    outlier_method="rolling_hampel",
)
preprocessor.fit(training_data)
processed_train = preprocessor.transform(training_data)
processed_validation = preprocessor.transform(validation_data)

values = processed_validation.data
input_was_missing = processed_validation.missing_mask
input_was_repaired = processed_validation.repaired_mask
target_is_available = processed_validation.target_available
anomalies = preprocessor.get_anomaly_masks()
statistics = preprocessor.get_statistics()
```

Forward filling uses only past observations and repairs at most three consecutive missing hourly inputs by default. It operates independently per station, resetting at every interval other than one hour. Leading missing values and longer missing runs remain NaN. It also supports categorical inputs such as wind direction without encoding them. A fill limit of zero disables forward filling. There is no backward filling or centered interpolation.

Optional `median_fallback=True` learns numeric feature medians in `fit(training_data)` only, independently per station. It fills values unresolved by causal forward filling. There is no median for wind direction and no fallback from another station. Entirely missing training features and unseen stations remain unresolved. `transform` never learns or updates medians. A caller is responsible for passing training data only to `fit`: these APIs cannot infer which partition a supplied frame represents.

Target labels are never filled, interpolated, or corrected as outliers. Explicit invalid target markers/infinities become NaN during cleaning, and their original availability is retained in `target_available`. Keep missing-target rows as potential historical context. When supervised samples are constructed in a later step, samples whose prediction-time target is unavailable must be excluded from training/evaluation. No sample/window construction is implemented here.

## Outlier flags and optional confirmed-input correction

- `StatisticalOutlierDetector(dataset_id, method="sigma", k=3)` fits a mean and population standard deviation on training inputs only. It flags deviations greater than `k * std` and can be sensitive to outliers in the training reference.
- `StatisticalOutlierDetector(dataset_id, method="hampel", k=3)` fits training medians and `1.4826 * MAD`, offering a more robust global reference. Both statistical detectors fit independent station references; unseen stations or entirely missing training features are ineligible for detection.
- `causal_rolling_hampel(clean, dataset_id, window_hours=24, k=3, min_history=6)` computes exact median and MAD of finite past raw inputs in `[t - 24h, t)`, independently per station. The current observation is excluded. The window is elapsed time rather than a fixed number of rows. Insufficient reference history yields no flag and an ineligible entry.

All detectors return `DetectionResult` containing `.mask`, `.statistics`, `.center`, `.scale`, and `.eligible`. They use only configured numeric predictors, never targets or raw categorical wind directions. NaN is not flagged as an outlier. Zero dispersion uses an absolute `1e-12` floor, so a constant value is safe and a departure can be flagged; near-constant rainfall may generate many review flags. Clean invalid values before calling detectors. Global detectors must be fitted before `.detect`; rolling detection does not need a statistical fit.

Detection never corrects measurements automatically. High pollutant concentrations can be genuine environmental events. Only after reviewing and confirming invalid **input** measurements should a caller opt into repair:

```python
from utils.preprocessing import repair_confirmed_inputs

# confirmed_invalid is a boolean DataFrame with exactly the cleaned index
# and configured numeric feature columns, in order. Never include the target.
repaired, repair_report = repair_confirmed_inputs(
    clean, "co", confirmed_invalid, limit=3,
)
```

This masks confirmed invalid numeric inputs and runs bounded causal input filling; unresolved entries remain NaN. The standalone filling/repair functions expect already cleaned, chronologically ordered, unique observations. The stateful preprocessor defaults to flag-only behavior and supports `outlier_method="none"`, `"sigma"`, `"hampel"`, or `"rolling_hampel"`.

## Independent transforms and online history

`fit` learns training-dependent statistics but does not seed sensor history. Default `transform` calls are independent and do not carry values across partitions or calls. This makes repeated validation/test transforms deterministic and prevents accidental state contamination.

For consecutive online chunks, explicitly use `transform(chunk, carry_history=True)`. Incoming online observations may omit the target column; `transform` creates an unavailable NaN label and a false target availability mask. It retains bounded **raw cleaned** history per station for rolling diagnostics and bounded filling; filled/median-repaired outputs never become new sensor observations. Chunks may interleave stations, but timestamps within each station must advance strictly without overlap. The earliest incoming observation is checked against that station's most recent retained observation. Temporal gaps still reset forward filling. `reset_history()` clears stream history without refitting statistics; call it between unrelated streams/experiments. For a deliberate train-to-validation history carryover, first transform the training partition with `carry_history=True`, then the validation partition; do not use future partitions to initialize history. Changing future observations cannot change previously processed observations with fixed fitted parameters.

## Feature and optional target scaling

```python
from utils.scaling import DatasetScaler

scaler = DatasetScaler("co", method="standard")
scaler.fit(processed_train.data, scale_target=True)
scaled_validation = scaler.transform(processed_validation.data)
# Predictions in target-scaled units can later be restored:
# physical_predictions = scaler.inverse_transform_target(predictions)

scaler.save("artifacts/scalers/co.joblib")
restored = DatasetScaler.load("artifacts/scalers/co.joblib")
```

Supported methods are `standard` (default), `minmax`, and `robust`. `fit_features` / `transform_features` and `fit_target` / `transform_target` expose separate operations. Target scaling is optional and independent; fit ignores unavailable training labels and transforms preserve NaN. Inverse target transformation accepts `(n,)` or `(n, 1)` predictions. Numeric feature columns must appear in the configuration's order; missing/reordered features and invalid dimensions/types raise errors. Metadata, raw wind direction, and an unscaled target are preserved. The numeric-only `transform_features` output has canonical configured feature order. Entirely missing training features cannot be scaled. NaN may remain after scaling; later sample construction must handle unresolved required inputs.

Fit scalers only on the training partition and reuse them for validation/test. Scaling is verified using synthetic fixtures in Step 03; no scaler is fitted to a complete real dataset. Load only trusted local joblib artifacts. Generated joblib artifacts are ignored by Git.

## Preliminary reports and verification

Run from the SmartSoft root in Windows PowerShell, using the existing local `.venv`:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe -m pytest -m 'not smoke' -q
.\.venv\Scripts\python.exe -m pytest -m smoke -q
.\.venv\Scripts\python.exe -m utils.preprocessing_reports
uv --cache-dir .cache/uv pip check --python .venv\Scripts\python.exe
```

The Step 03 environment uses Python 3.13.18 and includes pandas, NumPy, pytest, scikit-learn, matplotlib, joblib, and dependencies. The full Step 01 requirements remain a separate environment prerequisite. If Step 03 dependencies are absent, install them locally using:

```powershell
uv --cache-dir .cache/uv pip install --python .venv\Scripts\python.exe pandas numpy pytest scikit-learn matplotlib joblib
```

Reports are under `datasets/reports/preprocessing/`: four `<id>_preprocessing.json` files, `preprocessing_summary.md`, and four `figures/<id>_quality_diagnostics.png` images. Each image contains before/after missing-input counts, invalid-value distribution, first-seven-day raw/cleaned time series for one station/series, and causal input-anomaly flags. PRSA source `NA` tokens have already been decoded as NaN by the loader, so they appear in missing counts rather than explicit marker counts. Targets remain unavailable where missing. Diagnostics use fixed illustrative defaults, not tuned thresholds; rainfall/constant-feature flags and pollution peaks require scientific review. They must not be used for model selection or threshold tuning on the full dataset. No globally imputed/scaled datasets are exported. Source CSV SHA256 hashes are verified unchanged by report generation and smoke tests.

## Reference methodology and boundaries

The professor's `projet_soft_sensor/.../softsensor/pretraitement.py` was inspected read-only. It covers invalid tags, full-series 3-Sigma/global Hampel, centered rolling Hampel, interpolation-based repair, and robustly normalized PCA/Jolliffe diagnostics on low-variance components. SmartSoft implements original code for its real datasets: training-only global statistics, exact historical MAD, and bounded past-only repair. Centered filtering and interpolation are unsuitable for this production-compatible causal path and are not used. PCA-based multivariate anomaly detection is a potential future extension, not implemented here.

Step 03 does not implement chronological splitting, feature engineering, wind encoding, supervised/sliding windows, any regression/deep-learning model, training/evaluation, frontend, animations, or device integration.

## Step 04: shared feature engineering

Use the same default `FeatureEngineer` configuration for Linear Regression, MLP, LSTM, and 1D CNN. The defaults contain 14 numerical features for CO/NOx and 18 for SO2/O3. They retain the configured numerical inputs, add six calendar coordinates, and replace PRSA's raw wind direction in the numerical schema with two bearing coordinates. No parameters need fitting for these default deterministic transformations.

```python
from utils.config import FeatureEngineeringConfig, get_feature_config
from utils.feature_engineering import FeatureEngineer

# processed is the PreprocessingResult returned by the existing preprocessor.
engineer = FeatureEngineer("co", config=get_feature_config("co"))
engineered = engineer.transform(processed)
data = engineered.data                 # Original metadata/target plus additions
feature_names = engineer.get_feature_names()
numerical_inputs = engineered.features # Explicit ordered selection, excludes label
target_available = engineered.target_available
descriptions = engineered.descriptions
```

`transform` returns a `FeatureEngineeringResult` exposing `.data`, `.feature_names`, `.target_column`, `.metadata_columns`, `.descriptions`, `.config`, `.statistics`, and the original `.missing_mask`, `.repaired_mask`, `.anomaly_mask`, and `.target_available` when supplied through `PreprocessingResult`. None of these masks is an automatic anomaly correction. All rows and finite target values remain present; missing labels remain NaN. Incoming online packets without a target column receive an unavailable NaN target and a false availability mask.

You can pass an already cleaned/preprocessed DataFrame instead. If original missing indicators are enabled, pass the aligned original pre-fill boolean mask through `missing_mask=...`; the engineer will not infer originally missing values from repaired observations. Optional `target_available=...` must agree with the preserved labels. For a DataFrame without an original mask, `.missing_mask` remains `None` rather than pretending original availability is known. Inputs must be chronological and unique within each station, with normalized markers and numeric measurement types. The engineer preserves the caller's row indices and order, and rejects already-engineered inputs to prevent accidentally applying transformations twice.

### Calendar and compass geometry

`hour_sin/cos` use `2*pi*hour/24`; `day_of_week_sin/cos` use `2*pi*weekday/7` with Monday=0; `month_sin/cos` use `2*pi*(month-1)/12` with January=0. Sine/cosine pairs preserve adjacency at midnight, Sunday/Monday, and December/January. They describe recurring source-clock positions, not fitted environmental relationships or equal elapsed month durations. Source timestamps are not converted to a guessed timezone, and raw timestamp values are never numerical model inputs. Each calendar group can be disabled independently with `hour=False`, `day_of_week=False`, or `month=False`.

PRSA compass directions follow `N,NNE,NE,ENE,E,ESE,SE,SSE,S,SSW,SW,WSW,W,WNW,NW,NNW` at 22.5-degree increments. North=0 degrees and bearings increase clockwise. `wind_dir_sin=sin(theta)` and `wind_dir_cos=cos(theta)` encode the direction **from which** wind arrives; they are not wind-velocity components. Raw `wd` remains metadata, excluded from numerical inputs. Missing wind yields two NaNs. Unknown values raise by default; `unknown_wind="nan"` explicitly retains them as unavailable and reports their counts. Text normalization strips whitespace and accepts case-insensitive known bearings; it never maps an unknown direction to north. `wind_direction=False` disables the pair. `None` (the configuration constructor default) enables it only for configured PRSA wind inputs.

### Optional temporal experiments

```python
config = FeatureEngineeringConfig(
    lag_features=True, lag_columns=("TEMP",), lags=(1, 3, 6, 12, 24),
    rolling_statistics=True, rolling_columns=("TEMP",),
    rolling_windows=(3, 6, 12, 24), rolling_min_periods=2,
    rate_of_change=True, difference_columns=("TEMP",),
    missing_indicators=True,
)
engineer = FeatureEngineer("so2", config=config)
engineered = engineer.transform(processed_prsa)
```

Lags, rolling statistics, first differences, missing indicators, and station encoding are **disabled by default**. Column selectors refer exclusively to the task's original configured numerical inputs. They reject targets, timestamp/station metadata, raw wind direction, and unknown names. A `None` selector uses all configured original numerical inputs. Selected columns follow the central dataset order; lag hours and rolling windows are sorted/deduplicated for deterministic schemas.

Lags such as `TEMP_lag_6` select the observation exactly six hours earlier within the same continuous hourly station segment. A timestamp gap resets the segment, even when an older matching timestamp exists on the other side of that gap. Missing source measurements stay unavailable; no lag value is invented or interpolated.

Names such as `TEMP_rolling_mean_6`, `TEMP_rolling_std_6`, `TEMP_rolling_min_6`, and `TEMP_rolling_max_6` describe strictly historical values in `[t-6h,t)`. Current and future observations are excluded. `rolling_min_periods` is the minimum valid historical count (default 1); missing historical measurements are skipped only within the finite configured horizon, never filled. Standard deviation uses sample `ddof=1` by default and needs two observations; `rolling_std_ddof=0` selects population dispersion. Rolling windows never cross station boundaries or non-hourly timestamp steps.

`TEMP_delta_1` is the current value minus the previous hourly value, only when both are present in the same segment. `TEMP_was_missing` and other optional binary indicators come from the original preprocessing mask, so a measurement repaired by causal forward filling still has indicator 1. Indicators include configured categorical inputs if requested, but never include target availability. Anomaly flags are not model inputs. Feature engineering never modifies source measurements, deletes flagged observations, or performs further imputation. In particular, the long CO outage at Dongsi is not bridged: unavailable source history ages out of each finite horizon.

LSTM/CNN will receive temporal history through Step 05 windows; enabling extra lags/rolling inputs changes the information available to a model. Keep the common default for primary comparisons and explicitly match historical information across all four models in optional experiments. Identical column counts alone do not guarantee equal history: Step 05 must also align context horizons, for example by presenting static models with the same history in a flattened representation. No such sequence representation is implemented here. The demonstration plots are explanatory, not evidence for selecting features or window lengths.

### Explicit context for validation, testing, and online inference

```python
# Both arguments are already preprocessed source observations (or results).
current = engineer.transform(validation_observations, history=earlier_observations)
```

Calls do not retain implicit sensor history, and `fit` never initializes history. Supply earlier preprocessed observations explicitly to make validation/testing/chunked inference agree with a whole chronological transform. Retain at least the maximum enabled lag/window horizon, respecting station boundaries and the upstream preprocessing state policy. History must be strictly earlier than the earliest current observation per station; overlapping or future context raises. Historical observations of another station cannot populate the current station's features. Unsupported time gaps still reset every temporal feature. Default calls without history produce appropriate warm-up NaNs. Original current missing masks remain aligned independently of context. No final split or sequence builder is implemented here.

### Optional station encoding and stable schemas

```python
engineer = FeatureEngineer("so2", FeatureEngineeringConfig(station_encoding=True))
engineer.fit(training_observations)  # Training vocabulary only
validation = engineer.transform(validation_observations)
```

Station encoding is a sorted training-only vocabulary, appended as one-hot columns such as `station__Aotizhongxin`. Nontrivial category names are percent-escaped to avoid naming collisions. The raw station identifier remains metadata. Unknown stations raise by default. Explicit `unknown_station="ignore"` uses the unchanged training schema, returns all-zero station indicators for unseen stations, and reports their counts. `transform` never refits or extends the vocabulary. No station encoding is fitted on full real datasets in the Step 04 reports.

Numerical ordering is: original configured numerical inputs, enabled calendar pairs, wind pair, lags (column then lag), rolling features (column then window then configured statistic order), differences, original-missing indicators, and sorted station indicators. Always use `.features` or `.data.loc[:, list(result.feature_names)]`; selecting all numeric columns would risk including the numeric target. The existing `DatasetScaler` remains unchanged and selects original configured inputs only. It does **not** scale the complete engineered feature schema. Future engineered-feature scaling must explicitly select the returned names, fit on training data only, and preserve the same order during validation/testing. No engineered-data scaling fit is performed in Step 04.

### Reproduce Step 04 reports and tests

From the SmartSoft root in Windows PowerShell:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe -m utils.feature_engineering_reports
.\.venv\Scripts\python.exe -m pytest -m 'not smoke' -q
.\.venv\Scripts\python.exe -m pytest -m smoke -q
```

Outputs are `datasets/reports/feature_engineering/{co,nox,so2,o3}_features.json`, `feature_engineering_summary.md`, and `figures/`. JSONs record actual default schemas, descriptions, dtypes, missing counts, enabled/disabled groups, mask availability, source hashes, assumptions, and small example observations. Calendar/compass figures explain the default encodings. Optional lag, rolling, and difference figures use the first seven chronological days of one station/series, explicitly labelled as disabled-by-default demonstrations. Reports reuse stateless cleaning and the existing bounded forward fill with original masks, without fitting preprocessing statistics, scalers, or full-data station encoders. They do not export full engineered/imputed/scaled datasets.

The professor's `softsensor/regresseurs.py` was inspected read-only for causal regressor methodology. SmartSoft's original implementation adds station and timestamp-gap checks, forbids target histories, and includes no reference-project variable selection, model fitting, or splitting code. Step 04 stops before final chronological splitting, sliding-window generation, model architectures, training/evaluation, APIs/frontend, animations, and device integration.

## Step 05: identical chronological benchmark inputs

```python
from utils.data_pipeline import prepare_dataset
from utils.model_adapters import adapt_for_model

prepared = prepare_dataset("co", window_size=24)
lstm = adapt_for_model(prepared.train, "lstm")
cnn = adapt_for_model(prepared.train, "cnn")
mlp = adapt_for_model(prepared.train, "mlp")
linear = adapt_for_model(prepared.train, "linear")
batch = next(lstm.iter_batches(64))
```

`TimeSeriesConfig` controls the 70/15/15 ratios, optional `validation_start` / `test_start`, hourly sampling, window size, stride, prediction horizon, scaler, optional independent target scaling, bounded filling (0–3 hours), optional training medians, and recorded seed. Ratios use cumulative floor positions of **unique chronological timestamps before filtering labels**. All PRSA stations use the same global half-open date intervals. Explicit start dates override inferred boundaries. No random splitting occurs. Seed 42 is recorded for future model reproducibility; preparing these inputs uses no randomness.

Execution order is raw loading, stateless cleaning, splitting, training-only preprocessing fit, independent partition transformations, feature engineering, training-only engineered scaling, and sequence indexing. Each partition resets preprocessing, optional feature history, and sequences. Cross-partition context is deliberately unsupported for this conservative benchmark; configuration attempts to enable it fail explicitly. Missing targets remain NaN and useful historical rows remain present. Training median fallback and automatic anomaly correction remain disabled by default.

`DatasetScaler(..., feature_names=engineer.get_feature_names())` is the backward-compatible engineered-schema extension. Omitting names retains the original-input behavior described in Step 04. The pipeline fits all 14/18 required inputs using complete-input training observations, including useful context rows whose labels are missing. Required features without any usable training values, or no jointly complete training rows, cause explicit errors. Optional target scaling independently fits all available training labels. The physical targets and target unit remain available in each sequence sample and partition; `prepared.scaler.inverse_transform_target` restores target-scaled predictions.

`prepared.train`, `.validation`, and `.test` expose preprocessing results, unscaled engineered observations, and `.sequences`. The latter stores one contiguous float32 input array, float64 scaled/original target arrays, nanosecond timestamps, compact station codes, and valid start/end/target indices. `dataset[i]` returns a read-only window view and aligned metadata. No pandas operations or overlapping-window copies occur during sample iteration. `iter_batches` copies only the requested batch. `memory_estimate()` reports numeric storage and potential materialization payloads. `materialize()` is explicit and guarded at 256 MiB by default; `max_bytes=None` is an explicit opt-in. Counts are never truncated. Memory estimates exclude retained pandas frames, source caches, and runtime overhead.

Start candidates are 0, stride, 2×stride, ... separately per station. A candidate must contain exactly W hourly observations from one partition/station, finite inputs, and a finite target. Incomplete tail windows are rejected rather than shortened. Horizon zero is same-hour soft sensing: X[t-W+1..t] estimates y[t]; the current input sensors are available at inference. Positive horizons additionally require an uninterrupted timestamp path to y[t+h], inside the same partition. Intermediate labels may be missing. No target value or target availability enters the input schema. Candidate rejection priority is recorded; mutually exclusive counts sum to total rejected windows, while overlapping diagnostics must not be summed as unique rejections.

Samples are globally ordered by input endpoint time, then station. LSTM views have `(N,W,F)`, CNN views `(N,F,W)`, and both static model views `(N,W*F)`. Static flattening is C-order: oldest time first and canonical feature order within time. Every adapter delegates to the same accepted sample indices and preserves physical/model targets, timestamps, and station IDs; adapters never filter independently. `dataset.as_torch()` supplies a pickleable map-style wrapper compatible with PyTorch DataLoader, preserving metadata as nanosecond integers. No model architecture is involved.

Use `prepared.save_artifacts(directory)` to persist trusted preprocessing objects (without sensor histories or observation arrays), the fitted scaler, configuration, schema, and split metadata. `load_preparation_artifacts` validates dataset/schema/window compatibility. Unlabeled online preprocessing and feature contexts remain supported by previous steps; a future inference loop can accumulate a complete input window and apply the fitted transformations without fitting again. The supervised sequence dataset intentionally requires a label and is not an unlabeled live-inference service.

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe -m utils.time_series_reports
.\.venv\Scripts\python.exe -m pytest -q
```

Reports under `datasets/reports/time_series` include split dates, actual sequence/rejection counts, per-station availability, model shapes, memory estimates, PNG diagnostics and bounded offline Plotly sliding-window HTMLs. Test inputs are prepared and their completeness reported; no model/test performance or hyperparameter search occurs. Alternative windows remain training/validation-only experiments until the shared benchmark is formally fixed.

## Steps 06–09: metrics, displays, supervision, and persistence

`metrics.evaluate_regression` operates in physical units. Its residual is **actual minus predicted**; positive mean bias indicates underprediction. It returns MAE/MSE/RMSE, range-normalized RMSE (the denominator is recorded), R², Pearson r, mean bias, median absolute error, and maximum absolute error. Constant/insufficient cases return null with explanations. Failed predictions remain visible through PARTIAL/UNAVAILABLE status, valid-pair coverage and excluded indices; strict `invalid_policy="raise"` is available. Pass `predictions_scaled=True` and a matching fitted `target_scaler` to restore scaled predictions; actual values must already be in physical units. `evaluate_by_station` distinguishes pooled metrics, station macro averages, and sample-weighted station summaries. Comparisons/rankings require matching sample identifiers, actual values, dataset and units. No MAPE-based primary ranking is used.

`evaluate_acceptance` accepts explicit caller criteria; no criteria gives NOT_CONFIGURED, not PASS. Undefined metrics or incomplete coverage cannot pass. `measure_execution` times caller-supplied training/inference work using wall time with excluded warmups, repeated/batch timings, throughput, hardware and device metadata. CUDA execution is synchronized before/after measurement when requested; CPU-only installations explicitly reject CUDA timing. `count_trainable_parameters` and `serialized_model_size` inspect supplied real objects/files; foundation demos do not invent a model or a training time.

`visualization` provides recorded training/validation losses, best/early-stop markers, learning-rate history, consolidated regression plots, scatter/ideal diagonal, residual sequence/histogram/Q-Q, absolute-error evolution, station error distributions/performance, input correlations, chronological splits, model/metric comparisons, and sensor-quality missing/anomaly markers. Pass one physical dataset/unit for meaningful comparisons. Input correlations are descriptive, not automatic feature selection. Curves are separated at station, partition, and unsupported hourly gaps.

`animations` provides `animate_predictions`, `animate_training_history`, `animate_residuals`, `animate_supervision`, and `animate_model_comparison`. They accept shared physical prediction rows and return Plotly figures with play/pause/timeline controls. Explicit station/date selection, frame limits, stride, playback duration, and past-visible display windows bound cost. These affect displays only; evaluation never uses animation subsamples. Training frames use only supplied discrete epoch records. `export_html` can embed JavaScript for a standalone offline file or reuse a local directory bundle; `export_preview` and Pillow `export_gif` need no Kaleido/FFmpeg. `export_mp4` is optional and fails clearly when FFmpeg is absent.

`supervision.SensorSupervisor` receives ordered incremental observations and maintains independent station/device state. CUSUM uses `z=(actual-estimate-mu)/sigma`, `C+=max(0,C+ + z-k)`, `C-=max(0,C- - z-k)`, and an alarm at `max(C+,C-)>=h`. Mean/std must come from training or an explicit calibration interval; `calibrate_residual_reference` refuses test scope and zero-variance references rather than inventing a positive noise scale. k/h and physical residual/drift/spike thresholds are unconfigured by default. The two-hour timeout and persistence/recovery counts are operational policy defaults, not validated fault thresholds. Demo thresholds are explicitly illustrative.

States are WARMING_UP, NORMAL, SUSPECT, FAULT, RECOVERING, and UNAVAILABLE. Residual/offset/drift, frozen-window and spike/step evidence are causal candidates only; an abrupt current jump cannot yet be established as an isolated sensor failure. FAULT requires external confirmation. Valid trusted physical values are published even if statistically suspicious. Unavailable/confirmed-fault target measurements can use soft estimates only when the estimate is trusted/finite and every required independent input/context is valid. Otherwise output is unavailable, never fabricated. `check_input_health` checks supplied independent input arrays/mappings; an optional `input_values` argument enforces finite context even if a caller supplies an optimistic availability flag. The caller must also assess model applicability/domain; a finite prediction alone does not prove reliability. Residual monitoring needs both a valid physical measurement and an independently valid estimate.

Missing observations, non-finite values, unreceived packets and timeout heartbeats are separate availability evidence. Recovery and persistence counters reduce chatter, with configurable CUSUM reset policies. Raw preprocessing remains flag-only and unaffected. Configurations can be saved/loaded; `reset` clears per-station/all state. `fault_simulation.inject_fault` copies signals and labels reproducible spike/offset/drift/frozen/missing/disconnection events on synthetic or designated non-test intervals. Ground truth is never assigned to genuine pollution peaks. `evaluate_fault_events` uses one-to-one chronological overlap of alarm/fault intervals; extra alarm episodes are false positives. It records precision/recall/F1, healthy-observation false-alarm rate, fault coverage, detection delay, alarm-clearance recovery delay, independent soft availability and overall output availability. Unmatched or right-censored recovery stays null. No real failure performance is reported without annotations.

`result_schema` defines version 1.0 manifests, physical prediction rows and recorded history rows. `persistence.create_experiment` creates existing-model-compatible directories with collision-resistant IDs; artifacts are only created when supplied, never as fake model results. It saves trusted sklearn/joblib objects and PyTorch tensor state dictionaries (optional actual optimizer/architecture configuration), fitted preparation/scalers, figures and registered files. Checkpoints use safe weights-only loading. Schema/dataset/window/preprocessing compatibility and relative paths are validated. Discovery and a lightweight JSON index let a future frontend locate real runs without hardcoded paths; synthetic runs are excluded by default. Read `docs/experiment_schema.md` for the complete contract. No API/frontend/model architecture or training loop is implemented.

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe -m utils.visualization_demo
.\.venv\Scripts\python.exe -m utils.supervision_demo
.\.venv\Scripts\python.exe -m utils.persistence_demo
.\.venv\Scripts\python.exe -m pytest -q --junitxml=.cache/foundation/final_tests.xml
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m utils.foundation_report
```

Synthetic demonstrations are saved under `datasets/reports/visualization_demo`, `supervision_demo`, and `persistence_demo`; they are not trained-model results. Real data are used only for shared preparation/completeness diagnostics and smoke tests. All 13 raw sources remain immutable. The outstanding environment import verification is now complete in the existing Python 3.13.18 environment, including CPU PyTorch; CUDA is unavailable. The resolved requirements lock captures this Windows installation.

For conservative online publication, pass `input_missing_mask` from original preprocessing provenance when available. Any originally unavailable required input/context value vetoes substitution, even if a bounded fill produced a finite model input. This publication check is deliberately stricter than the benchmark's documented bounded-repair eligibility. The supplied `inputs_available` flag must also reflect independent sensor/model-domain checks; a finite engineered array alone cannot certify repaired raw measurements.
