# SmartSoft — completed shared backend foundation (Steps 05–09)

Verified on `main` using Python 3.13.18. Baseline: 135 passing tests. Final: **201 passing tests**, no failures/errors/skips. All **13 raw CSV SHA256 values are unchanged**. No model architecture, actual model training, final model evaluation, frontend/API, or device communication was implemented. Nothing was committed or pushed.

## Step 05 — shared benchmark preparation

Shared 70/15/15 unique-timestamp intervals precede target filtering and apply globally across PRSA stations. Training-only preprocessing and explicit engineered-schema scaling support 14/18 features. Every partition resets context. Window=24, stride=1, horizon=0 (same-hour soft sensing). Inputs are finite, station/partition/hourly boundaries respected, missing intermediate labels allowed, and missing endpoint labels rejected. Targets are never imputed; anomalies remain flag-only. Long input outages are not artificially repaired.

| Task | Validation starts | Test starts | Train sequences | Validation sequences | Test sequences | Features |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| co | 2004-12-08T15:00:00 | 2005-02-05T03:00:00 | 4,834 | 993 | 1,257 | 14 |
| nox | 2004-12-08T15:00:00 | 2005-02-05T03:00:00 | 4,876 | 1,018 | 1,253 | 14 |
| so2 | 2015-12-18T16:00:00 | 2016-07-24T20:00:00 | 256,433 | 59,087 | 57,601 | 18 |
| o3 | 2015-12-18T16:00:00 | 2016-07-24T20:00:00 | 257,197 | 58,794 | 57,296 | 18 |

Adapters are shape-only views of identical supervised sample IDs and metadata. LSTM `(N,24,14/18)`, CNN `(N,14/18,24)`, MLP/Linear Regression `(N,336/432)`. Flattening is oldest-time-first, canonical feature order inside each time step. PyTorch DataLoader uses the tested map-style wrapper; CPU execution is verified.

| Task | Partition | Observations | Candidates | Accepted | Rejected |
| --- | --- | ---: | ---: | ---: | ---: |
| co | train | 6,549 | 6,549 | 4,834 | 1,715 |
| co | validation | 1,404 | 1,404 | 993 | 411 |
| co | test | 1,404 | 1,404 | 1,257 | 147 |
| nox | train | 6,549 | 6,549 | 4,876 | 1,673 |
| nox | validation | 1,404 | 1,404 | 1,018 | 386 |
| nox | test | 1,404 | 1,404 | 1,253 | 151 |
| so2 | train | 294,528 | 294,528 | 256,433 | 38,095 |
| so2 | validation | 63,120 | 63,120 | 59,087 | 4,033 |
| so2 | test | 63,120 | 63,120 | 57,601 | 5,519 |
| o3 | train | 294,528 | 294,528 | 257,197 | 37,331 |
| o3 | validation | 63,120 | 63,120 | 58,794 | 4,326 |
| o3 | test | 63,120 | 63,120 | 57,296 | 5,824 |

| Task | Partition | Incomplete tail window | Target outside partition | Temporal gap | Non-finite input history | Missing/non-finite target |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| co | train | 23 | 0 | 0 | 264 | 1,428 |
| co | validation | 23 | 0 | 0 | 221 | 167 |
| co | test | 23 | 0 | 0 | 96 | 28 |
| nox | train | 23 | 0 | 0 | 264 | 1,386 |
| nox | validation | 23 | 0 | 0 | 221 | 142 |
| nox | test | 23 | 0 | 0 | 96 | 32 |
| so2 | train | 276 | 0 | 0 | 34,845 | 2,974 |
| so2 | validation | 276 | 0 | 0 | 3,094 | 663 |
| so2 | test | 276 | 0 | 0 | 4,581 | 662 |
| o3 | train | 276 | 0 | 0 | 31,442 | 5,613 |
| o3 | validation | 276 | 0 | 0 | 2,833 | 1,217 |
| o3 | test | 276 | 0 | 0 | 4,402 | 1,146 |

Exclusive rejection reasons follow priority: incomplete fixed window, unavailable future target (positive horizons only), temporal gap, non-finite input history, unavailable/non-finite target. They sum to rejected candidates. Overlapping diagnostics, with explicit bounds, are separately recorded in dataset JSONs and must not be added as unique exclusions. Per-station counts/available labels and full shapes are in [time-series reports](time_series/time_series_summary.md).

| Task | Training resident numerical arrays (MiB) | Hypothetical materialized training inputs only (MiB) |
| --- | ---: | ---: |
| co | 0.635 | 6.196 |
| nox | 0.636 | 6.250 |
| so2 | 33.958 | 422.589 |
| o3 | 33.975 | 423.848 |

These estimates exclude retained pandas preprocessing/feature frames, source caches, and Python/runtime overhead. Only one contiguous input matrix plus indices is stored; overlapping windows are not materialized by default. A 256 MiB explicit materialization guard prevents accidental large allocations; data and sample counts are never silently truncated. Fitted preprocessing/scalers/schema are persisted under `time_series/artifacts/<task>` without sequence arrays. Four offline training-only sliding-window HTML demonstrations share a local Plotly bundle; no prediction animation on real untrained models is generated.

## Step 06 — evaluation contracts

MAE, MSE, RMSE, recorded-reference-range NRMSE, R², Pearson r, mean bias, median absolute error and maximum absolute error are implemented. Residual is actual minus predicted; positive mean bias means underprediction. Physical units are restored before metrics. Undefined metrics are null with explanations. Failed predictions and coverage are explicit; strict mode can raise. Pooled, station macro and sample-weighted summaries remain distinct. Rankings require identical sample IDs/actuals/dataset/units and full coverage; NRMSE reference denominators must agree. Acceptance criteria are caller-defined and return NOT_CONFIGURED when absent. Timing utilities record CPU/CUDA methodology, warmups, per-call/sample latency and throughput; CUDA synchronization is implemented but cannot be hardware-tested here. Parameter count and serialized-size helpers inspect supplied actual objects. [Synthetic numerical example](metrics_demo.json) is not trained-model performance.

## Step 07 — scientific visualization and animations

Matplotlib PNG/optional SVG diagnostics cover recorded train/validation loss, learning rate, best/early-stop epochs, physical actual/predicted series/scatter/ideal line, residual time/histogram/Q-Q, absolute errors, station distributions/metrics, input correlations, split intervals, aligned model/metric comparisons, and missing/anomaly markers. Plotly animations cover prediction evolution, recorded training progression, residual evolution, supervision, and matched model comparison. Play/pause/timeline controls, station/date filters, frame limits/stride and visible history bound display cost. Curves are segmented at unsupported gaps and station/partition boundaries. Display subsampling never changes evaluation samples. Offline HTML, PNG previews and Pillow GIF exports were exercised; MP4 export is optional and no FFmpeg installation is added.

[Synthetic visualization demonstrations](visualization_demo/README.md): no models were trained and no real benchmark scores are claimed.

- [Consolidated synthetic regression PNG](visualization_demo/synthetic_regression.png)
- [Actual/predicted HTML](visualization_demo/synthetic_actual_vs_predicted.html)
- [Recorded toy training-progress HTML](visualization_demo/synthetic_training_progress.html)
- [Residual HTML](visualization_demo/synthetic_residual_evolution.html)
- [Aligned model-comparison HTML](visualization_demo/synthetic_model_comparison.html)
- [Bounded prediction GIF](visualization_demo/synthetic_actual_vs_predicted.gif)

## Step 08 — causal supervision

Independent station state supports residual thresholds, two-sided CUSUM, possible drift/offset/frozen/spike evidence, missing/non-finite/timeout checks, persistence and recovery. Defaults do not invent statistical fault thresholds. Configured CUSUM uses training/designated calibration references and refuses test calibration. Statistical candidates yield SUSPECT; FAULT requires external confirmation. Trusted physical measurements are retained; unavailable/confirmed-fault targets can use a valid trusted estimate only with independent input/context health. Original missing-input masks can conservatively veto publication even when preprocessing produced a finite filled value. Missing inputs never trigger fabricated substitutes. Residual monitoring is unavailable without both measurement and independently valid estimate. One-to-one event overlap, false alarms, precision/recall/F1, detection/alarm-recovery delay, fault coverage and availability are implemented only for reliable provided ground truth.

All six injected fault types are demonstrated on copies of synthetic signals. Demo k/h and physical thresholds are illustrative, not validated SmartSoft settings. No real-data fault performance is claimed. [Synthetic supervision figures and descriptions](supervision_demo/README.md), [interactive supervision HTML](supervision_demo/synthetic_supervision.html), [offset/CUSUM/status PNG](supervision_demo/synthetic_offset.png), and [synthetic event evaluation JSON](supervision_demo/synthetic_event_evaluation.json).

## Step 09 — portable result persistence

Versioned schema 1.0 standardizes manifests, physical predictions, recorded iterative histories, fitted preprocessing/scalers and model-framework-dependent state artifacts. UUID-suffixed runs never overwrite previous runs silently. Statuses CREATED/RUNNING/COMPLETED/FAILED are explicit. Manifests record provenance, hashes, configurations, feature order, units, split/window/horizon and applicable artifacts. Predictions preserve alignment; absent history/checkpoints/metrics are not fabricated. Torch tensor state dictionaries use weights-only loading; joblib is trusted-only. Compatibility checks validate dataset, order, dimensions, window/horizon and preprocessing. Relative paths, traversal, Windows reserved names and symlink escapes are guarded; reads verify artifact hashes. Discovery/index utilities support future frontend consumption without hardcoded paths. Synthetic demonstrations use a separate tree and are excluded from normal discovery.

[Shared schema documentation](../../docs/experiment_schema.md) and [synthetic persistence demonstration](persistence_demo/README.md). Real-model experiment records discovered: 0; discovery alone would not establish that a model was trained.

## Files created and modified

New utility modules under `smart-soft-saas-backend/utils`: `data_split.py`, `data_pipeline.py`, `time_series.py`, `model_adapters.py`, `time_series_reports.py`, `metrics.py`, `_chart_data.py`, `visualization.py`, `animations.py`, `demo_data.py`, `visualization_demo.py`, `supervision.py`, `fault_simulation.py`, `supervision_demo.py`, `result_schema.py`, `persistence.py`, `persistence_demo.py`, `foundation_report.py`.

New tests under `tests`: `test_data_split.py`, `test_time_series.py`, `test_data_pipeline.py`, `test_model_adapters.py`, `test_metrics.py`, `test_visualization.py`, `test_animations.py`, `test_supervision.py`, `test_fault_simulation.py`, `test_result_schema.py`, `test_persistence.py`, `test_shared_foundation_integration.py`. Existing scaling tests were extended. `utils/config.py`, `utils/scaling.py`, `utils/README.md`, root `.gitignore` and direct requirements were updated backward-compatibly. Root `README.md`, `configs/shared_benchmark.json`, `docs/experiment_schema.md`, and resolved `requirements-lock.txt` were added. Generated reports/demos are under `datasets/reports/` and fitted preparation artifacts are ignored by Git.

## Verification evidence

Full suite: 201 tests passed in 94.58s; failures=0, errors=0, skipped=0. The suite includes real preparation smoke tests for all four tasks, actual Dongsi outage checks, training-only fitting and fixed-parameter future-change causality tests, lazy sample identity/shape checks, and synthetic end-to-end metrics/charts/supervision/persistence integration.

Raw digests match their initial source baseline; the initial broad CSV inventory also included generated report CSVs, so the raw-source comparison explicitly selects the 13 named immutable source files and preserves their initial digests. No raw dataset or professor reference file was modified. Anomaly thresholds and flag-only preprocessing remain unchanged.

Python 3.13.18; PyTorch 2.15.0+cpu; CUDA available: False; pip check: No broken requirements found.. All declared primary library imports succeeded; [complete environment evidence](shared_foundation_environment.json). `requirements-lock.txt` records the resolved installation. CPU tensor serialization and DataLoader compatibility were exercised. CUDA execution and optional MP4 rendering are not claimed as tested on unavailable hardware/tools.

## Reproduce from the SmartSoft root

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m utils.time_series_reports
.\.venv\Scripts\python.exe -m utils.visualization_demo
.\.venv\Scripts\python.exe -m utils.supervision_demo
.\.venv\Scripts\python.exe -m utils.persistence_demo
.\.venv\Scripts\python.exe -m pytest -q --junitxml=.cache/foundation/final_tests.xml
.\.venv\Scripts\python.exe -m utils.foundation_report
```

## Assumptions, limitations, and next boundary

The benchmark uses source-clock hourly timestamps, same-hour sensing, and conservative partition resets. Optional positive horizons are supported but not used in primary reports. Alternative feature/window settings are validation-only experiments until the shared benchmark is established. Missing values remain unavailable; model sample eligibility is explicit. Synthetic demonstrations cannot establish real sensor-failure detection or model accuracy. Supervision needs independent inputs and model applicability information supplied by a caller; finite predictions alone do not prove reliability. Event metrics assume reliable annotations and explicit episode matching. Source caches and retained DataFrames add memory beyond numeric-array estimates. Full sequence materialization and actual training remain deliberate future operations.

No critical implementation blocker remains. CPU-only PyTorch/CUDA unavailability and optional FFmpeg absence are recorded limitations, not hidden successes. Stop here: Step 10 frontend setup requires user approval.
