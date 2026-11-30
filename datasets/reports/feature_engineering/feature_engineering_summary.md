# SmartSoft Step 04 — Shared feature engineering

Actual source diagnostics, with fixed defaults and clearly separate optional demonstrations. No full-data statistical preprocessing, feature selection, model optimization, final splits, or sequences. Source SHA256 hashes verified unchanged; all labels and observations retained. No full engineered, scaled, or imputed datasets are exported.

Inputs use stateless cleaning plus the existing three-hour bounded causal forward fill. Original pre-fill missing masks are retained. Anomaly flags never trigger corrections or become default model inputs.

| Task | Rows | Original numeric inputs | Calendar additions | Wind additions | Final default numerical count |
| --- | ---: | ---: | ---: | ---: | ---: |
| co | 9,357 | 8 | 6 | 0 | 14 |
| nox | 9,357 | 8 | 6 | 0 | 14 |
| so2 | 420,768 | 10 | 6 | 2 | 18 |
| o3 | 420,768 | 10 | 6 | 2 | 18 |

The six default calendar features encode hour, day of week, and month as sine/cosine pairs. January and Monday are zero-based positions; midnight and year/week boundaries stay adjacent on their circles. PRSA replaces raw categorical wd in the numeric schema with two clockwise meteorological bearing components; raw wd remains metadata. Missing directions yield NaN, and unknown directions raise by default.

Lag, rolling, first-difference, missing-indicator, and station one-hot features are disabled by default. Optional plots use one temperature input over the first seven days of one station/series, with original missing indicators also enabled in the demonstration schema. No selection is inferred from these full-source diagnostics.

## CO

[Complete feature JSON](co_features.json)

Ordered numerical inputs: `PT08.S1(CO)`, `PT08.S2(NMHC)`, `PT08.S3(NOx)`, `PT08.S4(NO2)`, `PT08.S5(O3)`, `T`, `RH`, `AH`, `hour_sin`, `hour_cos`, `day_of_week_sin`, `day_of_week_cos`, `month_sin`, `month_cos`.

| Generated default feature | Data type | Missing observations |
| --- | --- | ---: |
| hour_sin | float64 | 0 |
| hour_cos | float64 | 0 |
| day_of_week_sin | float64 | 0 |
| day_of_week_cos | float64 | 0 |
| month_sin | float64 | 0 |
| month_cos | float64 | 0 |

Missing targets retained: 1,683. Optional demonstration: 168 rows from single_series, 2004-03-10T18:00:00 through 2004-03-17T17:00:00; 44 numeric features including optional T histories and original-missing indicators. Its per-feature descriptions/default types, optional names and missing counts, and example rows are recorded in JSON. Station one-hot encoding is tested with synthetic training vocabularies; no real station encoder is fitted here.

![co feature diagnostics](figures/co_default_hour_cycle.png)

![co feature diagnostics](figures/co_default_month_cycle.png)

![co feature diagnostics](figures/co_optional_lags.png)

![co feature diagnostics](figures/co_optional_rolling.png)

![co feature diagnostics](figures/co_optional_rate_of_change.png)

## NOX

[Complete feature JSON](nox_features.json)

Ordered numerical inputs: `PT08.S1(CO)`, `PT08.S2(NMHC)`, `PT08.S3(NOx)`, `PT08.S4(NO2)`, `PT08.S5(O3)`, `T`, `RH`, `AH`, `hour_sin`, `hour_cos`, `day_of_week_sin`, `day_of_week_cos`, `month_sin`, `month_cos`.

| Generated default feature | Data type | Missing observations |
| --- | --- | ---: |
| hour_sin | float64 | 0 |
| hour_cos | float64 | 0 |
| day_of_week_sin | float64 | 0 |
| day_of_week_cos | float64 | 0 |
| month_sin | float64 | 0 |
| month_cos | float64 | 0 |

Missing targets retained: 1,639. Optional demonstration: 168 rows from single_series, 2004-03-10T18:00:00 through 2004-03-17T17:00:00; 44 numeric features including optional T histories and original-missing indicators. Its per-feature descriptions/default types, optional names and missing counts, and example rows are recorded in JSON. Station one-hot encoding is tested with synthetic training vocabularies; no real station encoder is fitted here.

![nox feature diagnostics](figures/nox_default_hour_cycle.png)

![nox feature diagnostics](figures/nox_default_month_cycle.png)

![nox feature diagnostics](figures/nox_optional_lags.png)

![nox feature diagnostics](figures/nox_optional_rolling.png)

![nox feature diagnostics](figures/nox_optional_rate_of_change.png)

## SO2

[Complete feature JSON](so2_features.json)

Ordered numerical inputs: `PM2.5`, `PM10`, `NO2`, `CO`, `O3`, `TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`, `hour_sin`, `hour_cos`, `day_of_week_sin`, `day_of_week_cos`, `month_sin`, `month_cos`, `wind_dir_sin`, `wind_dir_cos`.

| Generated default feature | Data type | Missing observations |
| --- | --- | ---: |
| hour_sin | float64 | 0 |
| hour_cos | float64 | 0 |
| day_of_week_sin | float64 | 0 |
| day_of_week_cos | float64 | 0 |
| month_sin | float64 | 0 |
| month_cos | float64 | 0 |
| wind_dir_sin | float64 | 97 |
| wind_dir_cos | float64 | 97 |

Missing targets retained: 9,021. Optional demonstration: 168 rows from Aotizhongxin, 2013-03-01T00:00:00 through 2013-03-07T23:00:00; 51 numeric features including optional TEMP histories and original-missing indicators. Its per-feature descriptions/default types, optional names and missing counts, and example rows are recorded in JSON. Station one-hot encoding is tested with synthetic training vocabularies; no real station encoder is fitted here.

![so2 feature diagnostics](figures/so2_default_hour_cycle.png)

![so2 feature diagnostics](figures/so2_default_month_cycle.png)

![so2 feature diagnostics](figures/so2_default_wind_direction.png)

![so2 feature diagnostics](figures/so2_optional_lags.png)

![so2 feature diagnostics](figures/so2_optional_rolling.png)

![so2 feature diagnostics](figures/so2_optional_rate_of_change.png)

## O3

[Complete feature JSON](o3_features.json)

Ordered numerical inputs: `PM2.5`, `PM10`, `SO2`, `NO2`, `CO`, `TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`, `hour_sin`, `hour_cos`, `day_of_week_sin`, `day_of_week_cos`, `month_sin`, `month_cos`, `wind_dir_sin`, `wind_dir_cos`.

| Generated default feature | Data type | Missing observations |
| --- | --- | ---: |
| hour_sin | float64 | 0 |
| hour_cos | float64 | 0 |
| day_of_week_sin | float64 | 0 |
| day_of_week_cos | float64 | 0 |
| month_sin | float64 | 0 |
| month_cos | float64 | 0 |
| wind_dir_sin | float64 | 97 |
| wind_dir_cos | float64 | 97 |

Missing targets retained: 13,277. Optional demonstration: 168 rows from Aotizhongxin, 2013-03-01T00:00:00 through 2013-03-07T23:00:00; 51 numeric features including optional TEMP histories and original-missing indicators. Its per-feature descriptions/default types, optional names and missing counts, and example rows are recorded in JSON. Station one-hot encoding is tested with synthetic training vocabularies; no real station encoder is fitted here.

![o3 feature diagnostics](figures/o3_default_hour_cycle.png)

![o3 feature diagnostics](figures/o3_default_month_cycle.png)

![o3 feature diagnostics](figures/o3_default_wind_direction.png)

![o3 feature diagnostics](figures/o3_optional_lags.png)

![o3 feature diagnostics](figures/o3_optional_rolling.png)

![o3 feature diagnostics](figures/o3_optional_rate_of_change.png)

## Integration and limitations

Use `FeatureEngineer.transform(PreprocessingResult)` to preserve original missing, repaired, anomaly, and target availability masks. For a DataFrame, supply `missing_mask` explicitly when enabling original-missing indicators. Use `result.features` or `result.data.loc[:, list(result.feature_names)]` as the model-input schema; never select all numeric columns indiscriminately because labels/metadata can be numeric too.

Histories use only configured original numeric inputs. Lags select exact preceding hourly rows inside contiguous station segments. Rolling statistics use [t-window,t), skipping missing observations subject to an explicit minimum count; std uses sample ddof=1 by default. First differences need two finite hourly neighbors. Long missing runs are not filled by feature engineering. Current calendar encoding and known wind directions remain available independently of measurement history.

Validation/testing/online history is an explicit already preprocessed DataFrame (or PreprocessingResult) supplied through `history`. It must be strictly earlier per station; overlapping/future context raises. Independent calls have independent warm-up NaN. Station encoding uses a sorted training-only vocabulary and a stable schema; unknown stations either raise or are explicitly logged and represented with all-zero one-hot values.

All four models should share the default 14/18-feature configuration. Lag/rolling features are optional extra experiments; LSTM/CNN will obtain history from Step 05 sequences, so comparisons must match historical information. No supervised sequences, model architecture, split, scaling fit, or training is implemented here. The existing DatasetScaler handles original numeric inputs only, not the expanded schema; future engineered-feature scaling must explicitly use the returned ordered names and fit on training data alone.

## Reproduce from the SmartSoft root

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe -m utils.feature_engineering_reports
.\.venv\Scripts\python.exe -m pytest -q
```
