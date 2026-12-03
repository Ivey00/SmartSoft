# SmartSoft Linear Regression

Salma's benchmark fits one scikit-learn ordinary least squares model per gas. The model estimates concentration at hour *t* by adding an intercept to a weighted sum of the input values from *t − 23 hours* through *t*. Fitting finds the coefficients that minimize squared errors on the eligible training windows.

The course tutorial describes causal inputs and chronological splitting in section 6 and the ordinary least squares baseline in section 7. SmartSoft supplies the air-quality datasets, window configuration and evaluation contract used here.

## Run the benchmark

Use the Python environment described in the [project README](../../../README.md). From the repository root in PowerShell, expose the shared backend and run the model entry point.

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe .\smart-soft-saas-backend\smart-sensors-models\LINEAR-REGRESSION\train.py
```

The command runs CO, NOx, SO₂ and O₃ in order. Append `--dataset co`, `--dataset nox`, `--dataset so2` or `--dataset o3` to run one gas. Each invocation creates a new run directory under `LINEAR-REGRESSION/results/<dataset>/<run_id>/`.

## Benchmark and sample alignment

- [Shared benchmark configuration](../../../configs/shared_benchmark.json) selects the datasets and the 70/15/15 chronological split, 24-hour input window, one-hour stride and same-hour target.
- `prepare_dataset` loads AirQualityUCI for CO and NOx and Beijing PRSA for SO₂ and O₃. It applies shared cleaning, causal missing-input handling, feature engineering and training-only feature scaling. The shared preparation determines which windows have complete inputs and an available endpoint label. Its ordered feature schema excludes the target.
- `adapt_for_model(partition, "linear")` supplies the flattened windows in time order, with the shared feature order within each hour. CO and NOx have 336 values per window. SO₂ and O₃ have 432. The training matrix is materialized for the least-squares fit, which can require substantial RAM on PRSA. Validation and test prediction use batches of up to 4,096 windows.
- The estimator is fitted once on the training split. Every eligible validation and test prediction is written with its shared sample ID, timestamp, station when available, and measured concentration. Metrics use the target's physical unit and all eligible samples in their respective partition.

## Read the results

- `metrics.json` holds the shared validation and test metrics. RMSE and MAE use the gas's original unit. R² measures fit relative to a constant mean prediction. Use the sample and target hashes to confirm alignment before comparing with another model.
- `predictions.csv` holds the aligned validation and test predictions. Residual means measured concentration minus estimated concentration. A positive residual indicates underestimation.
- `station_metrics.json` summarizes PRSA errors for each station. `figures/test_regression.png` shows the test fit and residuals using the shared plotting function.
- `fit_diagnostics.json` records fit time, coefficient count, numerical rank and saved model size. Rank below the number of coefficients indicates that the solver treated some directions as redundant, so individual weights should be interpreted with care. Fit time measures the estimator's fit call after input preparation.
- `report.md` links the saved artifacts. The checkpoint and fitted preparation files reproduce the fitted model and its input transformations. Load joblib files only from trusted runs.

### Official benchmark

MAE and RMSE use the unit in the table. MSE uses its square. All eligible validation and test windows have predictions. The verified summary also includes range-normalized RMSE and its denominator, Pearson correlation, mean bias, median absolute error and maximum absolute error.

| Gas | Partition | Unit | Windows | MAE | MSE | RMSE | R² |
|---|---|---|---:|---:|---:|---:|---:|
| CO | Validation | mg/m³ | 993 | 0.553 | 0.588 | 0.767 | 0.767 |
| CO | Test | mg/m³ | 1,257 | 0.539 | 0.423 | 0.650 | 0.733 |
| NOx | Validation | ppb | 1,018 | 72.53 | 10,344.09 | 101.71 | 0.824 |
| NOx | Test | ppb | 1,253 | 63.34 | 7,124.44 | 84.41 | 0.772 |
| SO₂ | Validation | µg/m³ | 59,087 | 10.93 | 257.13 | 16.04 | −0.077 |
| SO₂ | Test | µg/m³ | 57,601 | 13.10 | 420.45 | 20.50 | −1.157 |
| O₃ | Validation | µg/m³ | 58,794 | 25.02 | 1,064.08 | 32.62 | 0.683 |
| O₃ | Test | µg/m³ | 57,296 | 24.18 | 971.40 | 31.17 | 0.526 |

AirQualityUCI provides one hourly series with metal-oxide sensor readings and environmental measurements. The CO and NOx reference targets are `CO(GT)` and `NOx(GT)`. Beijing PRSA provides hourly pollutant and weather measurements across 12 stations. Its targets are `SO2` and `O3`, with the same time boundaries at every station. Current readings of the other configured pollutants are required inputs for PRSA.

### Why SO₂ test R² is negative

Replaying the saved checkpoint on 256,433 training windows gave RMSE 15.61 µg/m³ and R² 0.561. On validation RMSE was 16.04 µg/m³ and R² was −0.077. The mean measured concentration fell from 17.52 µg/m³ in training to 12.16 on validation and 10.62 on test. Meanwhile, mean predictions rose to 20.59 on validation and remained at 19.72 on test. The model's mean overestimation was 8.44 and 9.10 µg/m³, respectively.

On test, the standard deviation was 13.96 µg/m³ for measurements and 22.43 µg/m³ for predictions. A predictor fixed to the test mean has RMSE 13.96 µg/m³ by definition. A constant based only on the training mean has test RMSE 15.57 µg/m³. The fitted model's 20.50 µg/m³ RMSE exceeded both. Squared mean bias accounts for 19.7% of its test MSE. The wider prediction distribution and weaker temporal agreement also matter. Pearson correlation declined from 0.749 in training to 0.667 on validation and 0.575 on test.

SO₂ had strong and partly redundant inputs. At training endpoints, PM2.5 and PM10 had Pearson *r* = 0.856, and temperature and the month cosine had *r* = −0.886. CO's correlation with SO₂ dropped from 0.609 on training to 0.552 on validation, and the mean month sine shifted by 0.677 standardized units. Across the flattened training matrix the numerical rank was 386 of 432, and the ratio of largest to smallest retained singular value was approximately 1,080. These results limit interpretation of individual lag weights. Rank deficiency alone does not establish the cause of the holdout error.

The shared sequence checks confirmed that every accepted SO₂ example spans exactly 23 elapsed hours across 24 readings at one station, with the label at the final hour and partition boundaries respected. Forward filling uses at most three earlier hours and anomaly flags do not change observations. The test split rejected 4,581 candidate windows with nonfinite input history and 662 with unavailable targets, after earlier exclusions were applied. Its 57,601 eligible windows all had valid predictions. Missing-data exclusions affect how broadly this score can be generalized. The observed target shift, overprediction and increased prediction spread explain the degraded score on the eligible sample set. There was no change to the benchmark or test-driven tuning. The SO₂ run's `so2_diagnostics.json` and training and validation correlation figures provide the underlying evidence.

### Verify archived results and view the figures

From the repository root, with the same PowerShell environment as above, pass one run directory per gas to the validation command. This recomputes metrics using the shared evaluator, checks stored artifact hashes and adds any missing diagnostic exports. It does not fit a new estimator.

```powershell
$linear = 'smart-soft-saas-backend/smart-sensors-models/LINEAR-REGRESSION'
$runs = @(
    "$linear/results/co/20261130T220312-47153d6a26b3"
    "$linear/results/nox/20261130T220326-0dcc2fa24450"
    "$linear/results/so2/20261130T220419-bf2a37c1fc2b"
    "$linear/results/o3/20261130T220739-bece8c8740e6"
)
.\.venv\Scripts\python.exe "$linear/validate.py" @runs
.\.venv\Scripts\python.exe -m pytest -q "$linear/test_linear_regression.py"
```

Use the new run paths after reproducing the fit on another checkout. Git ignores the local run directories. The validator combines the eight metric rows in `results/verified_metrics_summary.csv` and registers each gas's summary in its own manifest.

The shared test figure covers measured and predicted concentrations over time, scatter against the ideal diagonal, residuals over time, residual histograms and normal Q–Q plots, and absolute-error evolution. PRSA runs also have station-error plots. Both standalone HTML animations use measured/predicted concentrations or residuals and are playable offline. Their scope file records the first seven eligible days of the chosen series or PRSA station and the frame stride. The static evaluation and metrics use the full eligible test samples. Ordinary least squares has a single fit and no per-epoch learning curve.

### Inference from saved runs

Supply a JSON array with canonical raw observation field names from the shared dataset configuration. Include `timestamp` as a local timezone-naive ISO string, all independent raw sensor fields, and `station` for PRSA. Use one station per request. Provide at least 24 consecutive hourly observations ending at the desired estimate hour. When available, retain the preceding three raw hours as causal context for bounded forward filling at the start of the window. Use JSON `null` for missing readings. The reference gas concentration is optional and is ignored if present.

```powershell
.\.venv\Scripts\python.exe "$linear/inference.py" $runs[0] path/to/observations.json
```

For a future backend, add the model directory alongside the shared backend on the Python module search path. Load `from inference import LinearSensor`, instantiate `LinearSensor(run_directory)` from a trusted, completed run, and call `predict_latest(records)` for each request. The response uses standard JSON types and includes the gas, run, timestamp, station, physical unit, prediction, availability, and reason. Short histories, gaps and unresolved required inputs produce a null prediction and an explicit reason. The `nonnegative` flag identifies estimates that meet the physical lower bound. Ordinary least squares can produce negative values, which remain visible to preserve the original model output. The method uses fitted preprocessing only and keeps no request history. The host supplies the station's historical observations and chooses the trusted run.

### Complete scientific study

The model has one output. Its equation is `y_hat = intercept + sum(coefficient[lag, feature] * standardized_input[lag, feature])`. The fitted checkpoint stores 336 weights and one intercept for CO and NOx, or 432 weights and one intercept for PRSA. The scikit-learn configuration uses an intercept and unconstrained ordinary least squares. This is a direct least-squares fit with no epoch history or hyperparameter search. The four benchmarks share the same accepted sample counts as the LSTM reference. See `benchmark_replay.json` in each local run for training metrics, sample and target digests, timing, numerical rank, checkpoint size and PRSA station RMSE extremes.

Run the supplementary study from the repository root with the same `$linear`, `$runs`, and `PYTHONPATH` defined above. The original model checkpoints, metrics and predictions remain the baseline. The notebook environment also needs `nbformat`, `nbclient`, `nbconvert`, and `ipykernel`.

```powershell
.\.venv\Scripts\python.exe "$linear/complete_analysis.py" @runs
.\.venv\Scripts\python.exe "$linear/build_notebook.py"
.\.venv\Scripts\python.exe -m pytest -q "$linear/test_linear_regression.py"
.\.venv\Scripts\python.exe -m pytest -q
```

The [executed notebook](notebooks/Linear_Regression_Complete_Analysis.ipynb) and [HTML export](notebooks/Linear_Regression_Complete_Analysis.html) cover dataset quality, fitting, station metrics, timing, supervision and restored inference. Each official run registers coefficient tables and figures, replay diagnostics and supervision artifacts. The local `results/comparison/` folder contains the four-task CSV, JSON, figure and Markdown report. Estimator timings use one-row and 256-row calls on prepared arrays. The total timing includes adapter batching and conversion. Hardware and methodology appear in the timing records.

Each gas uses the first 24 eligible validation residuals at its selected station for calibration and a later contiguous 23-hour validation sequence for six fault replays. The shared supervisor applies residual and CUSUM rules. The annotated fault interval is used to score detection. Statistical suspicion alone retains the trusted physical measurement. Missing or externally confirmed faulty measurements can use an available nonnegative estimate when independent inputs are usable. The saved replay reports include alarm precision, recall, F1, delay, recovery and availability. These are controlled injections on real archived signal pairs. Field detection and calibration across other seasons, stations and severities remain unverified.

For batch requests, call `predict_batch([history_a, history_b])` on the loaded sensor or add `--batch` to the JSON CLI command. Each history is validated independently and outputs retain the original request order. Each history must contain one station, as in the single-estimate interface. Temperature and humidity from a DHT11 alone do not supply the required input schema.
