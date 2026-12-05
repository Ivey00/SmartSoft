# SmartSoft: real local model training and integration

Environment: Python 3.13.18; PyTorch 2.15.0+cpu; scikit-learn 1.9.1; NumPy 2.5.5; pandas 3.1.1; CPU; CUDA available: False.

Available at start: 16.05 GiB RAM; 125.99 GiB disk. Frameworks were reused without upgrading; pip check: No broken requirements found.

Windows CIM resource queries were denied by the execution sandbox. The recorded RAM/disk/CPU values were obtained successfully through Win32 memory status, filesystem disk usage and the runtime CPU counter.

Original team architectures and validation-selected configurations were preserved. Existing LSTM checkpoints were reused. No hyperparameter tuning used test scores.

| Model | Pollutant | Status | Test RMSE | Test R² | Unit | Artifact path |
|---|---|---|---:|---:|---|---|
| linear | co | VERIFIED | 0.650422 | 0.733277 | mg/m³ | smart-soft-saas-backend\smart-sensors-models\LINEAR-REGRESSION\results\co\20261203T201428-66e1405dd2b4 |
| cnn | co | VERIFIED | 0.485479 | 0.851402 | mg/m³ | smart-soft-saas-backend\smart-sensors-models\CNN\results\co\20261203T202056-e2fb48020315 |
| lstm | co | VERIFIED | 0.459921 | 0.866636 | mg/m³ | smart-soft-saas-backend\smart-sensors-models\LSTM\results\co\20261201T161106-b7153127f70e |
| mlp | co | VERIFIED | 0.484754 | 0.851846 | mg/m³ | smart-soft-saas-backend\smart-sensors-models\MLP\results\co\20261203T200803-6c52184583b6 |
| linear | nox | VERIFIED | 84.406400 | 0.772070 | ppb | smart-soft-saas-backend\smart-sensors-models\LINEAR-REGRESSION\results\nox\20261203T201445-d08960bbe6af |
| cnn | nox | VERIFIED | 141.397339 | 0.360363 | ppb | smart-soft-saas-backend\smart-sensors-models\CNN\results\nox\20261203T202116-81bdc3c682e4 |
| lstm | nox | VERIFIED | 151.444950 | 0.266228 | ppb | smart-soft-saas-backend\smart-sensors-models\LSTM\results\nox\20261201T161118-7e2d6810dd95 |
| mlp | nox | VERIFIED | 138.698620 | 0.384546 | ppb | smart-soft-saas-backend\smart-sensors-models\MLP\results\nox\20261203T201042-bf8950dd800b |
| linear | so2 | VERIFIED | 20.504963 | -1.156840 | µg/m³ | smart-soft-saas-backend\smart-sensors-models\LINEAR-REGRESSION\results\so2\20261203T201524-f395013db422 |
| cnn | so2 | VERIFIED | 14.695513 | -0.107821 | µg/m³ | smart-soft-saas-backend\smart-sensors-models\CNN\results\so2\20261203T202223-e2c4ad51781f |
| lstm | so2 | VERIFIED | 17.813281 | -0.627751 | µg/m³ | smart-soft-saas-backend\smart-sensors-models\LSTM\results\so2\20261201T161209-3fa401ac1817 |
| mlp | so2 | VERIFIED | 14.944601 | -0.145694 | µg/m³ | smart-soft-saas-backend\smart-sensors-models\MLP\results\so2\20261203T201121-6b99fdcaf386 |
| linear | o3 | VERIFIED | 31.167367 | 0.525949 | µg/m³ | smart-soft-saas-backend\smart-sensors-models\LINEAR-REGRESSION\results\o3\20261203T201659-351e76535a8b |
| cnn | o3 | VERIFIED | 18.531353 | 0.832413 | µg/m³ | smart-soft-saas-backend\smart-sensors-models\CNN\results\o3\20261203T202804-47cdc69055c7 |
| lstm | o3 | VERIFIED | 18.402059 | 0.834744 | µg/m³ | smart-soft-saas-backend\smart-sensors-models\LSTM\results\o3\20261201T165728-327dbd49029e |
| mlp | o3 | VERIFIED | 19.416715 | 0.816018 | µg/m³ | smart-soft-saas-backend\smart-sensors-models\MLP\results\o3\20261203T201302-72906ca79fd1 |

## Recorded timings

| Model | Pollutant | Training + validation / OLS fit (s) | Native HTTP inference execution (ms) |
|---|---|---:|---:|
| linear | co | 0.162 | 431.483 |
| cnn | co | 5.668 | 1611.616 |
| lstm | co | 10.727 | 157.754 |
| mlp | co | 1.389 | 1598.432 |
| linear | nox | 0.153 | 164.185 |
| cnn | nox | 14.898 | 1668.766 |
| lstm | nox | 34.234 | 407.436 |
| mlp | nox | 1.687 | 1640.968 |
| linear | so2 | 6.244 | 166.421 |
| cnn | so2 | 276.561 | 2244.073 |
| lstm | so2 | 2693.030 | 319.832 |
| mlp | so2 | 47.587 | 1869.950 |
| linear | o3 | 8.316 | 157.462 |
| cnn | o3 | 756.132 | 2035.685 |
| lstm | o3 | 1510.160 | 989.255 |
| mlp | o3 | 46.886 | 1893.010 |

## Timing and reproducibility

`final_results.csv` includes MAE, MSE, RMSE, R², actual recorded training/validation (or OLS fit) duration, and measured HTTP inference execution time for each run. HTTP execution time includes first-use restoration when applicable; it is distinct from the pure forward timings in neural artifacts.

Full framework versions and resource checks: `environment.json`. Full training/export/reload logs: `logs/`. Exact worker commands: `*_command.json`. Per-run metrics/hash/label/inference verification: `<model>_<task>.json`. Native API responses and comparison checks: `http_verification.json`.

PowerShell activation, original configurations, execution/recovery, verification and app startup: `docs/local_training.md`.

## Scientific observations

Metrics use complete accepted benchmark windows in physical units. Prediction coverage does not represent all raw source hours. Statistical flags remain candidates, not confirmed sensor failures. Negative R² and negative estimates are retained honestly. MLP SO₂ is diagnostic-only; no automatic fallback is enabled. The test set remains excluded from fitting and configuration selection.

## Integration

16/16 model/task combinations passed HTTP discovery, nonempty saved prediction-chart data, metrics downloads, and native inference. 8/8 task/split comparisons passed exact four-model alignment checks.

Raw files unchanged: True; catalog artifact warnings: 0. All five frontend browser scenarios passed, including all 16 real model/task selections, disappearance of missing-artifact warnings, actual prediction charts and native inference. See browser_tests.json. ESP32/MQTT remain pending and historical mode stays visible.

## Errors

None.

## Final verification

- 12 missing CNN/MLP/Linear Regression models trained locally; the 4 valid LSTM models preserved and reloaded.
- 223 backend tests passed with 0 failures/errors/skips (backend_tests.xml).
- 5 browser scenarios passed with 0 failures/skips/flaky results (browser_tests.json).
- Production TypeScript/Vite build passed.
- All 16 HTTP model/task checks and all 8 four-model task/split comparisons passed; no catalog artifact warnings.
- All 13 raw CSVs still match the original quality-review hash inventory. No team model source, architecture or raw dataset was modified; nothing was committed or pushed.

All four SO2 models have negative test R². Their outputs and errors are preserved honestly; successful technical integration is not a predictive-performance acceptance decision. No final-test scores were used to retune the models.
