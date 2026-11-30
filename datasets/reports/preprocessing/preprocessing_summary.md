# Preliminary preprocessing data quality diagnostics

Actual raw CSVs; fixed illustrative defaults only. Do not use full-dataset diagnostics to tune thresholds, choose models, or estimate validation/test performance. No training medians, global outlier references, or scalers were fitted to these datasets. Raw source SHA256 hashes were verified unchanged.

| Task | Rows before/after | Exact duplicates removed | Conflicting timestamps | Invalid markers | Infinity | Missing targets | Unresolved input cells after causal fill | Flagged input cells / rows | Gaps | Stations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| co | 9,357/9,357 | 0 | 0 | 4,611 | 0 | 1,683 | 2,592 | 3,917 / 2,522 | 0 | N/A |
| nox | 9,357/9,357 | 0 | 0 | 4,567 | 0 | 1,639 | 2,592 | 3,917 / 2,522 | 0 | N/A |
| so2 | 420,768/420,768 | 0 | 0 | 0 | 0 | 9,021 | 34,362 | 432,322 / 221,719 | 0 | 12 |
| o3 | 420,768/420,768 | 0 | 0 | 0 | 0 | 13,277 | 32,390 | 450,014 / 230,530 | 0 | 12 |

Invalid-marker counts include both predictors and the target. Missing targets are never filled. Anomaly counts concern only numerical inputs, using raw cleaned histories. Forward filling covers configured inputs (including wind direction), at most three consecutive hourly entries; it does not cross station boundaries or temporal gaps.

Hampel reference: historical median and 1.4826 × MAD; 24 elapsed hours excluding the current observation, minimum six finite historical values, k=3. Zero MAD uses a 1e-12 floor. Flags can represent valid pollution episodes or departures from constant rainfall; no outliers are automatically corrected.

## CO

[Detailed JSON](co_preprocessing.json)

![Preliminary co diagnostics](figures/co_quality_diagnostics.png)

| Feature | Missing before repair | Repaired cells | Unresolved cells | Rolling Hampel flags |
| --- | ---: | ---: | ---: | ---: |
| PT08.S1(CO) | 366 | 42 | 324 | 285 |
| PT08.S2(NMHC) | 366 | 42 | 324 | 279 |
| PT08.S3(NOx) | 366 | 42 | 324 | 488 |
| PT08.S4(NO2) | 366 | 42 | 324 | 401 |
| PT08.S5(O3) | 366 | 42 | 324 | 339 |
| T | 366 | 42 | 324 | 424 |
| RH | 366 | 42 | 324 | 422 |
| AH | 366 | 42 | 324 | 1279 |

- Missing target labels remain unavailable for supervised samples; their rows are retained for historical context.
- Anomaly flags require scientific review; no input or target outlier was automatically corrected.
- No training-dependent imputation/scaling was fitted; chronological splitting is deferred.
- Some input values remain NaN after three-hour forward filling.

## NOX

[Detailed JSON](nox_preprocessing.json)

![Preliminary nox diagnostics](figures/nox_quality_diagnostics.png)

| Feature | Missing before repair | Repaired cells | Unresolved cells | Rolling Hampel flags |
| --- | ---: | ---: | ---: | ---: |
| PT08.S1(CO) | 366 | 42 | 324 | 285 |
| PT08.S2(NMHC) | 366 | 42 | 324 | 279 |
| PT08.S3(NOx) | 366 | 42 | 324 | 488 |
| PT08.S4(NO2) | 366 | 42 | 324 | 401 |
| PT08.S5(O3) | 366 | 42 | 324 | 339 |
| T | 366 | 42 | 324 | 424 |
| RH | 366 | 42 | 324 | 422 |
| AH | 366 | 42 | 324 | 1279 |

- Missing target labels remain unavailable for supervised samples; their rows are retained for historical context.
- Anomaly flags require scientific review; no input or target outlier was automatically corrected.
- No training-dependent imputation/scaling was fitted; chronological splitting is deferred.
- Some input values remain NaN after three-hour forward filling.

## SO2

[Detailed JSON](so2_preprocessing.json)

![Preliminary so2 diagnostics](figures/so2_quality_diagnostics.png)

| Feature | Missing before repair | Repaired cells | Unresolved cells | Rolling Hampel flags |
| --- | ---: | ---: | ---: | ---: |
| PM2.5 | 8739 | 4543 | 4196 | 62927 |
| PM10 | 6449 | 3515 | 2934 | 51830 |
| NO2 | 12116 | 5540 | 6576 | 39972 |
| CO | 20701 | 7200 | 13501 | 61734 |
| O3 | 13277 | 6575 | 6702 | 50445 |
| TEMP | 398 | 318 | 80 | 17701 |
| PRES | 393 | 317 | 76 | 51058 |
| DEWP | 403 | 323 | 80 | 58643 |
| RAIN | 390 | 318 | 72 | 14650 |
| wd | 1822 | 1725 | 97 | N/A (categorical) |
| WSPM | 318 | 270 | 48 | 23362 |

- Missing target labels remain unavailable for supervised samples; their rows are retained for historical context.
- Anomaly flags require scientific review; no input or target outlier was automatically corrected.
- No training-dependent imputation/scaling was fitted; chronological splitting is deferred.
- Some input values remain NaN after three-hour forward filling.
- Wind direction remains categorical; encoding is deferred.

## O3

[Detailed JSON](o3_preprocessing.json)

![Preliminary o3 diagnostics](figures/o3_quality_diagnostics.png)

| Feature | Missing before repair | Repaired cells | Unresolved cells | Rolling Hampel flags |
| --- | ---: | ---: | ---: | ---: |
| PM2.5 | 8739 | 4543 | 4196 | 62927 |
| PM10 | 6449 | 3515 | 2934 | 51830 |
| SO2 | 9021 | 4291 | 4730 | 68137 |
| NO2 | 12116 | 5540 | 6576 | 39972 |
| CO | 20701 | 7200 | 13501 | 61734 |
| TEMP | 398 | 318 | 80 | 17701 |
| PRES | 393 | 317 | 76 | 51058 |
| DEWP | 403 | 323 | 80 | 58643 |
| RAIN | 390 | 318 | 72 | 14650 |
| wd | 1822 | 1725 | 97 | N/A (categorical) |
| WSPM | 318 | 270 | 48 | 23362 |

- Missing target labels remain unavailable for supervised samples; their rows are retained for historical context.
- Anomaly flags require scientific review; no input or target outlier was automatically corrected.
- No training-dependent imputation/scaling was fitted; chronological splitting is deferred.
- Some input values remain NaN after three-hour forward filling.
- Wind direction remains categorical; encoding is deferred.

## Reproduce from the SmartSoft root

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe -m utils.preprocessing_reports
.\.venv\Scripts\python.exe -m pytest -q
```
