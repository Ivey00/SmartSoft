# SmartSoft LSTM soft sensors

Four independent PyTorch regressors estimate the current CO, NOx, SO2 or O3 concentration using 24 hourly observations of independent sensors. CO/NOx use AirQualityUCI; SO2/O3 use Beijing PRSA's 12 stations. All implementation and local experiment artifacts stay in this directory on `LSTM-By-Firdaous`. Shared utilities, other models, raw CSVs and the professor's reference project are read-only. Nothing is committed or pushed automatically.

The shared benchmark remains authoritative: chronological 70/15/15 splits, stride 1, horizon 0, training-fitted StandardScaler, unscaled targets, three-hour bounded causal input filling, no target imputation, no station/partition crossing, and flag-only anomaly handling. `utils.data_pipeline.prepare_dataset` supplies the ordered schemas and lazy sequence datasets; `utils.model_adapters.adapt_for_model` supplies the LSTM view. Target-missing and invalid-input windows are excluded using the common sample policy. A Dongsi CO outage cannot be bridged by the three-hour fill.

The architecture is `LSTM(F,64) → Dropout(0.2) → LSTM(64,32) → last time → Linear(32,16) → ReLU → Linear(16,1)`. Separate recurrent modules support the unequal hidden widths. States reset for each window. Inputs have shape `(batch,24,F)` and outputs `(batch,)`. CO/NOx have 14 features and **33,569 parameters**; SO2/O3 have 18 features and **34,593 parameters**. Dimensions, dropout and recurrent layer counts are configurable through `ModelConfig`.

Adam starts at learning rate 0.001, MSE loss, batch 64, maximum 100 epochs, patience 10, gradient clipping 1, optional weight decay, and ReduceLROnPlateau with patience 3/factor 0.5. Epoch losses are weighted by sample count. Only training windows are shuffled. Best checkpoints use validation loss exclusively. Training history is real; smoke runs are labeled and rejected by final evaluation.

Use the existing root `.venv`. This study found Python 3.13.18, PyTorch 2.15.0+cpu, 12 logical CPUs and approximately 31.7 GiB physical RAM, with about 8.9 GiB available at initial inspection. CUDA is unavailable. `pip check` passed. NumPy, pandas, scikit-learn, Matplotlib, Plotly, joblib, Jupyter, ipykernel and pytest were present. Dependencies and hardware are also recorded in each experiment manifest. No installation is required in this workspace.

From the repository root in Windows PowerShell:

```powershell
$python = '.\.venv\Scripts\python.exe'
$lstm = 'smart-soft-saas-backend/smart-sensors-models/LSTM'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLCONFIGDIR = Join-Path (Get-Location) "$lstm/.cache/matplotlib"

& $python "$lstm/run_all.py" integrity
& $python "$lstm/run_all.py" prepare --dataset all
& $python "$lstm/run_all.py" smoke --dataset all
& $python "$lstm/run_all.py" train --dataset all

# Optional validation-only search; do this BEFORE final-test evaluation.
& $python "$lstm/run_all.py" optimize --dataset co --epochs 20 --max-trials 3

# Substitute a real printed run path; select a final configuration on validation first.
$run = "$lstm/results/co/<run-id>"
& $python "$lstm/run_all.py" evaluate --dataset co --run $run
& $python "$lstm/run_all.py" evaluate --dataset co --run $run --evaluate-test
& $python "$lstm/run_all.py" supervision --dataset co --run $run

# After all four training runs finish: evaluate missing final artifacts, run
# supervision, consolidate results, execute/export the notebook, and verify.
& $python "$lstm/run_all.py" finalize --evaluate-test

# Optional recovery into a NEW run with identical training configuration.
& $python "$lstm/run_all.py" train --dataset co --resume "$run/checkpoints/resume.pt"

# Build only if intentionally replacing the notebook structure, then execute.
# & $python "$lstm/build_notebook.py"
& $python "$lstm/run_all.py" notebook
& $python "$lstm/verify_study.py"
& $python "$lstm/run_all.py" integrity
```

`--dataset` accepts `co`, `nox`, `so2`, `o3`, or `all` for training/preparation. Training settings include `--epochs`, `--batch-size`, `--learning-rate`, `--seed`, `--device`, and `--threads`. Defaults use two PyTorch CPU threads and Windows-safe `num_workers=0`. `smoke` uses the first 256 train/validation sequences for at most two epochs; full training never truncates the benchmark. Smoke-estimated full PRSA epoch times were 45–53 seconds. Actual durations include resource contention: the first SO2 epoch overlapped the shared tests and took roughly 27 minutes. These wall times are not isolated architecture speed benchmarks.

Each execution creates a new collision-safe shared `ExperimentRun`. Evaluation directories are exclusive: validation-only and final test exports have separate destinations and cannot silently overwrite an existing evaluation. Recovery files are explicitly replaced atomically after complete epochs. Resume restores model/optimizer/scheduler, best state, history and random states; it starts a new experiment with lineage supplied by the CLI recovery path. Only load trusted local joblib/checkpoint files. Recovery checkpoints contain Python RNG state and require trusted deserialization; deployed inference loads state dictionaries with `weights_only=True` and supports CPU loading of CUDA-trained weights.

The optimizer implements a small seeded random search without test access. The primary study uses the full baseline benchmark; optional optimization remains unexecuted because of CPU cost. Do not tune these selected models after observing their final-test scores. A new study needs a separate untouched evaluation policy.

Inference in a Python process with this directory on `sys.path`:

```python
from inference import LSTMPredictor

predictor = LSTMPredictor(run_directory, device='cpu')
# Raw canonical feature columns, timestamp, and station for PRSA.
# At least 24 consecutive hourly rows from one station; optionally retain
# three preceding raw hours to supply causal filling context.
response = predictor.predict_history(raw_history_dataframe)

# Advanced use only: already standardized windows in the SAVED feature order.
values = predictor.predict_scaled(scaled_windows, feature_names=predictor.feature_names)
```

Raw feature order is validated. The target is optional and ignored. Missing required columns, temporal gaps, mixed stations and incompatible dimensions raise explicit errors. Invalid current independent input sensors or unresolved context yield an unavailable response with no invented concentration. Batch inference uses `predict_scaled`; preparation artifacts and `utils.scaling` handle the standardization. The response contains model/dataset, timestamp, station, physical unit, availability, input validation status and concentration. It is a reusable inference module, without transport/frontend integration.

Result structure follows the shared schema:

```text
results/<task>/<run-id>/
  manifest.json, config.json, history.csv, training_summary.json
  checkpoints/best_model.pt, checkpoints/resume.pt
  preprocessing/{feature_schema.json,preparation.joblib,scaler.joblib,metadata.json}
  evaluation_validation/                 # optional validation-only review
  evaluation_final/                      # explicit final evaluation
    metrics.json, station_metrics.json, performance.json, predictions.csv
    training.png, regression_full.png, regression_display_first_240.png
    station_errors.png, station_<name>_first_240.png
    predictions.html, residuals.html, training.html, plotly.min.js
  predictions.csv, metrics.json, report.md
  supervision/{results.json,<fault>.csv,<fault>.png,<fault>.html}
  analysis/                              # training-only notebook EDA
results/comparison/{selected_runs.json,metrics.csv,metrics.json,comparison.png,report.md}
results/integrity/{before.json,after.json}
results/verification.json
notebooks/LSTM_Complete_Analysis.ipynb
notebooks/LSTM_Complete_Analysis.html
```

`metrics.json` contains all shared metrics, physical units, normalization denominator, coverage, and sample alignment hashes. Residual and mean bias mean **actual minus predicted**. NRMSE is RMSE divided by the recorded evaluation target range, not a percentage. Validation and test results remain separate. Station reports include global, per-station, macro and sample-weighted summaries. Prediction coverage is coverage of accepted benchmark windows, not all original source hours. No scientific acceptance thresholds are configured: acceptance is `NOT_CONFIGURED`.

Full-sample regression figures and station distributions accompany bounded chronological examples. Shared plotters segment gaps and stations. Plotly HTML is the primary interactive format and uses a local offline bundle. No GIF preview is required to view the results. Notebook EDA adds specialized distribution/missingness/seasonality panels where the shared plot API has no equivalent, while reusing its correlation and evaluation plotters. It never replaces shared dataset loading, preprocessing, windows, metrics, persistence or supervision.

The notebook contains 18 sections covering physical/soft sensors, reproducibility, four-task EDA, preprocessing, feature engineering, windowing, LSTM equations/diagrams, architecture, recorded training, four separate evaluations, comparison, animations, supervision, restored inference and limitations. It loads saved artifacts by default; `RUN_TRAINING=False` makes retraining an explicit opt-in. Executed outputs and an HTML export are preserved. If artifacts are missing, sections report their actual unavailable status.

Supervision uses real model predictions with simulated faults on copies of validation targets. CUSUM mean/std come from training residuals; the residual threshold is the 99th percentile of absolute validation residuals. CUSUM k=0.5/h=5 are illustrative, not scientifically validated. Statistical alarms imply suspicion, not confirmed physical failure. Missing/disconnected target measurements permit fallback only when independent inputs remain valid; a separate input-failure fixture demonstrates unavailable output. CO's experiment uses a continuous interval; NOx's longest eligible validation interval is only 23 hours, so its events are shorter. Delay estimates are limited by these display/event intervals. All figures clearly label simulation.

Verification commands:

```powershell
# The extended Windows path avoids the shared persistence tests' long temporary names.
$testRoot = '\\?\' + (Join-Path (Get-Location) "$lstm/test-runtime")
& $python -m pytest "$lstm/test_model.py" "$lstm/test_inference.py" -q -o addopts= --basetemp $testRoot -p no:cacheprovider
& $python -m pytest tests -q -o addopts= --basetemp $testRoot -p no:cacheprovider
```

Current verification: 16 LSTM tests passed, one CUDA test skipped, including four near-zero-residual CSV round-trip cases. Shared tests: 199 passed initially; two failed only because deeply nested temporary paths exceeded Windows path limits, and both passed when rerun with an extended path (201 passing tests in total). `verify_study.py` checks artifact hashes, all original CSV hashes, complete canonical validation/test sample IDs and original targets, reloaded checkpoints, metric round trips, best-epoch selection, and executed notebook cells. The initial source inventory matches the pre-existing shared inventory after normalizing path separators; raw datasets were never written.

The first CO/NOx CSV export exposed float32 formatting precision against double residuals. Original CSVs are preserved as `predictions_float32_original.csv`, and `csv_precision_repair.json` documents restoration of exact binary float32 predictions followed by full-precision CSV export. No model was retrained or selected using this repair.

Deterministic settings improve reproducibility on the same environment; exact bitwise agreement across versions/devices is not promised. Sensor drift, different stations/devices, temporal distribution shifts and excluded missing windows limit generalization. Gas models require their complete independent feature schema and cannot run using only DHT11 temperature/humidity. ESP32, MQTT and frontend integration require compatible inputs or separate retraining and remain outside this implementation.

Actual benchmark scores, selected checkpoint paths, per-station results and durations are recorded in [the generated comparison report](results/comparison/report.md), [verification](results/verification.json), and [the executed notebook](notebooks/LSTM_Complete_Analysis.ipynb). Generated results/checkpoints remain local and are ignored by the repository's existing Git rules; distribute the complete run directories separately when sharing results.

Actual held-out baseline results (all accepted test windows; 100% prediction coverage):

| Task | Unit | Test windows | MAE | RMSE | NRMSE | R² | Best / completed epochs | Training seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CO | mg/m³ | 1,257 | 0.315 | 0.460 | 0.0622 | 0.8666 | 2 / 12 | 10.73 |
| NOx | ppb | 1,253 | 115.079 | 151.445 | 0.1621 | 0.2662 | 34 / 44 | 34.23 |
| SO2 | µg/m³ | 57,601 | 9.847 | 17.813 | 0.0596 | −0.6278 | 6 / 16 | 2693.03 |
| O3 | µg/m³ | 57,296 | 11.383 | 18.402 | 0.0369 | 0.8347 | 2 / 12 | 1510.16 |

These configurations were selected without test tuning. SO2 is worse than the test-mean reference in squared error despite positive correlation. Its mean bias is −8.770 µg/m³ (overprediction); NOx's mean bias is +105.210 ppb (underprediction). These observations do not establish environmental causes or deployment suitability. NRMSE depends on each target's evaluation range; a small NRMSE alone does not establish good explained variance. Training times include the resource contention described above.

Selected validation checkpoints:

- [CO](results/co/20261201T161106-b7153127f70e/checkpoints/best_model.pt)
- [NOx](results/nox/20261201T161118-7e2d6810dd95/checkpoints/best_model.pt)
- [SO2](results/so2/20261201T161209-3fa401ac1817/checkpoints/best_model.pt)
- [O3](results/o3/20261201T165728-327dbd49029e/checkpoints/best_model.pt)
