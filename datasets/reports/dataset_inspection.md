# SmartSoft dataset inspection

Generated from the actual raw CSV files by `utils.data_inspection`.

Missing target percentages include NaN and the AirQuality -200 sentinel. Other missing-value counts below refer to NaN; -200 is reported separately. Numerical statistics retain -200. No imputation, filtering, resampling, or splitting was performed.

AirQuality dates are explicitly parsed as day/month/year. Timestamps are timezone-naive: the CSVs supply no timezone metadata. AirQuality has one time series and no station identifier. PRSA continuity is checked separately for each station; stations are never joined end to end.

| Dataset | Source | Rows | Features | Target (unit) | Missing target | Stations | Date range | Status |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| co | AirQualityUCI | 9,357 | 8 | CO(GT) (mg/m³) | 17.9865% | N/A | 2004-03-10T18:00:00 to 2005-04-04T14:00:00 | success |
| nox | AirQualityUCI | 9,357 | 8 | NOx(GT) (ppb) | 17.5163% | N/A | 2004-03-10T18:00:00 to 2005-04-04T14:00:00 | success |
| so2 | Beijing PRSA | 420,768 | 11 | SO2 (µg/m³) | 2.1439% | 12 | 2013-03-01T00:00:00 to 2017-02-28T23:00:00 | success |
| o3 | Beijing PRSA | 420,768 | 11 | O3 (µg/m³) | 3.1554% | 12 | 2013-03-01T00:00:00 to 2017-02-28T23:00:00 | success |

## D1 - CO

Shape: [9357, 10]. Expected frequency: 1h. Duplicate rows: 0. Duplicate timestamps within a station/series: 0. Gaps: 0; missing hourly observations: 0.

Detailed machine-readable report: [co_inspection.json](co_inspection.json).

| Column | Type | NaN count | NaN % | -200 count |
| --- | --- | ---: | ---: | ---: |
| timestamp | datetime64[us] | 0 | 0.0000 | 0 |
| PT08.S1(CO) | float64 | 0 | 0.0000 | 366 |
| PT08.S2(NMHC) | float64 | 0 | 0.0000 | 366 |
| PT08.S3(NOx) | float64 | 0 | 0.0000 | 366 |
| PT08.S4(NO2) | float64 | 0 | 0.0000 | 366 |
| PT08.S5(O3) | float64 | 0 | 0.0000 | 366 |
| T | float64 | 0 | 0.0000 | 366 |
| RH | float64 | 0 | 0.0000 | 366 |
| AH | float64 | 0 | 0.0000 | 366 |
| CO(GT) | float64 | 0 | 0.0000 | 1683 |

### Numerical statistics (raw values)

| Column | Count | Mean | Std | Min | 25% | Median | 75% | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PT08.S1(CO) | 9357 | 1049 | 329.83 | -200 | 921 | 1053 | 1221 | 2040 |
| PT08.S2(NMHC) | 9357 | 894.6 | 342.33 | -200 | 711 | 895 | 1105 | 2214 |
| PT08.S3(NOx) | 9357 | 794.99 | 321.99 | -200 | 637 | 794 | 960 | 2683 |
| PT08.S4(NO2) | 9357 | 1391.5 | 467.21 | -200 | 1185 | 1446 | 1662 | 2775 |
| PT08.S5(O3) | 9357 | 975.07 | 456.94 | -200 | 700 | 942 | 1255 | 2523 |
| T | 9357 | 9.7783 | 43.204 | -200 | 10.9 | 17.2 | 24.1 | 44.6 |
| RH | 9357 | 39.485 | 51.216 | -200 | 34.1 | 48.6 | 61.9 | 88.7 |
| AH | 9357 | -6.8376 | 38.977 | -200 | 0.6923 | 0.9768 | 1.2962 | 2.231 |
| CO(GT) | 9357 | -34.208 | 77.657 | -200 | 0.6 | 1.5 | 2.6 | 11.9 |

### Time series

| Station/series | Rows | Start | End | Duplicate timestamps | Gaps |
| --- | ---: | --- | --- | ---: | ---: |
| single_series | 9357 | 2004-03-10T18:00:00 | 2005-04-04T14:00:00 | 0 | 0 |

## D2 - NOx

Shape: [9357, 10]. Expected frequency: 1h. Duplicate rows: 0. Duplicate timestamps within a station/series: 0. Gaps: 0; missing hourly observations: 0.

Detailed machine-readable report: [nox_inspection.json](nox_inspection.json).

| Column | Type | NaN count | NaN % | -200 count |
| --- | --- | ---: | ---: | ---: |
| timestamp | datetime64[us] | 0 | 0.0000 | 0 |
| PT08.S1(CO) | float64 | 0 | 0.0000 | 366 |
| PT08.S2(NMHC) | float64 | 0 | 0.0000 | 366 |
| PT08.S3(NOx) | float64 | 0 | 0.0000 | 366 |
| PT08.S4(NO2) | float64 | 0 | 0.0000 | 366 |
| PT08.S5(O3) | float64 | 0 | 0.0000 | 366 |
| T | float64 | 0 | 0.0000 | 366 |
| RH | float64 | 0 | 0.0000 | 366 |
| AH | float64 | 0 | 0.0000 | 366 |
| NOx(GT) | float64 | 0 | 0.0000 | 1639 |

### Numerical statistics (raw values)

| Column | Count | Mean | Std | Min | 25% | Median | 75% | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PT08.S1(CO) | 9357 | 1049 | 329.83 | -200 | 921 | 1053 | 1221 | 2040 |
| PT08.S2(NMHC) | 9357 | 894.6 | 342.33 | -200 | 711 | 895 | 1105 | 2214 |
| PT08.S3(NOx) | 9357 | 794.99 | 321.99 | -200 | 637 | 794 | 960 | 2683 |
| PT08.S4(NO2) | 9357 | 1391.5 | 467.21 | -200 | 1185 | 1446 | 1662 | 2775 |
| PT08.S5(O3) | 9357 | 975.07 | 456.94 | -200 | 700 | 942 | 1255 | 2523 |
| T | 9357 | 9.7783 | 43.204 | -200 | 10.9 | 17.2 | 24.1 | 44.6 |
| RH | 9357 | 39.485 | 51.216 | -200 | 34.1 | 48.6 | 61.9 | 88.7 |
| AH | 9357 | -6.8376 | 38.977 | -200 | 0.6923 | 0.9768 | 1.2962 | 2.231 |
| NOx(GT) | 9357 | 168.62 | 257.43 | -200 | 50 | 141 | 284 | 1479 |

### Time series

| Station/series | Rows | Start | End | Duplicate timestamps | Gaps |
| --- | ---: | --- | --- | ---: | ---: |
| single_series | 9357 | 2004-03-10T18:00:00 | 2005-04-04T14:00:00 | 0 | 0 |

## D3 - SO2

Shape: [420768, 14]. Expected frequency: 1h. Duplicate rows: 0. Duplicate timestamps within a station/series: 0. Gaps: 0; missing hourly observations: 0.

Detailed machine-readable report: [so2_inspection.json](so2_inspection.json).

| Column | Type | NaN count | NaN % | -200 count |
| --- | --- | ---: | ---: | ---: |
| timestamp | datetime64[us] | 0 | 0.0000 | 0 |
| station | str | 0 | 0.0000 | 0 |
| PM2.5 | float64 | 8739 | 2.0769 | 0 |
| PM10 | float64 | 6449 | 1.5327 | 0 |
| NO2 | float64 | 12116 | 2.8795 | 0 |
| CO | float64 | 20701 | 4.9198 | 0 |
| O3 | float64 | 13277 | 3.1554 | 0 |
| TEMP | float64 | 398 | 0.0946 | 0 |
| PRES | float64 | 393 | 0.0934 | 0 |
| DEWP | float64 | 403 | 0.0958 | 0 |
| RAIN | float64 | 390 | 0.0927 | 0 |
| wd | str | 1822 | 0.4330 | 0 |
| WSPM | float64 | 318 | 0.0756 | 0 |
| SO2 | float64 | 9021 | 2.1439 | 0 |

### Numerical statistics (raw values)

| Column | Count | Mean | Std | Min | 25% | Median | 75% | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PM2.5 | 4.1203e+05 | 79.793 | 80.822 | 2 | 20 | 55 | 111 | 999 |
| PM10 | 4.1432e+05 | 104.6 | 91.772 | 2 | 36 | 82 | 145 | 999 |
| NO2 | 4.0865e+05 | 50.639 | 35.128 | 1.0265 | 23 | 43 | 71 | 290 |
| CO | 4.0007e+05 | 1230.8 | 1160.2 | 100 | 500 | 900 | 1500 | 10000 |
| O3 | 4.0749e+05 | 57.372 | 56.662 | 0.2142 | 11 | 45 | 82 | 1071 |
| TEMP | 4.2037e+05 | 13.539 | 11.436 | -19.9 | 3.1 | 14.5 | 23.3 | 41.6 |
| PRES | 4.2038e+05 | 1010.7 | 10.474 | 982.4 | 1002.3 | 1010.4 | 1019 | 1042.8 |
| DEWP | 4.2036e+05 | 2.4908 | 13.794 | -43.4 | -8.9 | 3.1 | 15.1 | 29.1 |
| RAIN | 4.2038e+05 | 0.064476 | 0.821 | 0 | 0 | 0 | 0 | 72.5 |
| WSPM | 4.2045e+05 | 1.7297 | 1.2464 | 0 | 0.9 | 1.4 | 2.2 | 13.2 |
| SO2 | 4.1175e+05 | 15.831 | 21.651 | 0.2856 | 3 | 7 | 20 | 500 |

### Time series

| Station/series | Rows | Start | End | Duplicate timestamps | Gaps |
| --- | ---: | --- | --- | ---: | ---: |
| Aotizhongxin | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Changping | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Dingling | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Dongsi | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Guanyuan | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Gucheng | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Huairou | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Nongzhanguan | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Shunyi | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Tiantan | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Wanliu | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Wanshouxigong | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |

Unique wd values: E, ENE, ESE, N, NE, NNE, NNW, NW, S, SE, SSE, SSW, SW, W, WNW, WSW.

## D4 - O3

Shape: [420768, 14]. Expected frequency: 1h. Duplicate rows: 0. Duplicate timestamps within a station/series: 0. Gaps: 0; missing hourly observations: 0.

Detailed machine-readable report: [o3_inspection.json](o3_inspection.json).

| Column | Type | NaN count | NaN % | -200 count |
| --- | --- | ---: | ---: | ---: |
| timestamp | datetime64[us] | 0 | 0.0000 | 0 |
| station | str | 0 | 0.0000 | 0 |
| PM2.5 | float64 | 8739 | 2.0769 | 0 |
| PM10 | float64 | 6449 | 1.5327 | 0 |
| SO2 | float64 | 9021 | 2.1439 | 0 |
| NO2 | float64 | 12116 | 2.8795 | 0 |
| CO | float64 | 20701 | 4.9198 | 0 |
| TEMP | float64 | 398 | 0.0946 | 0 |
| PRES | float64 | 393 | 0.0934 | 0 |
| DEWP | float64 | 403 | 0.0958 | 0 |
| RAIN | float64 | 390 | 0.0927 | 0 |
| wd | str | 1822 | 0.4330 | 0 |
| WSPM | float64 | 318 | 0.0756 | 0 |
| O3 | float64 | 13277 | 3.1554 | 0 |

### Numerical statistics (raw values)

| Column | Count | Mean | Std | Min | 25% | Median | 75% | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PM2.5 | 4.1203e+05 | 79.793 | 80.822 | 2 | 20 | 55 | 111 | 999 |
| PM10 | 4.1432e+05 | 104.6 | 91.772 | 2 | 36 | 82 | 145 | 999 |
| SO2 | 4.1175e+05 | 15.831 | 21.651 | 0.2856 | 3 | 7 | 20 | 500 |
| NO2 | 4.0865e+05 | 50.639 | 35.128 | 1.0265 | 23 | 43 | 71 | 290 |
| CO | 4.0007e+05 | 1230.8 | 1160.2 | 100 | 500 | 900 | 1500 | 10000 |
| TEMP | 4.2037e+05 | 13.539 | 11.436 | -19.9 | 3.1 | 14.5 | 23.3 | 41.6 |
| PRES | 4.2038e+05 | 1010.7 | 10.474 | 982.4 | 1002.3 | 1010.4 | 1019 | 1042.8 |
| DEWP | 4.2036e+05 | 2.4908 | 13.794 | -43.4 | -8.9 | 3.1 | 15.1 | 29.1 |
| RAIN | 4.2038e+05 | 0.064476 | 0.821 | 0 | 0 | 0 | 0 | 72.5 |
| WSPM | 4.2045e+05 | 1.7297 | 1.2464 | 0 | 0.9 | 1.4 | 2.2 | 13.2 |
| O3 | 4.0749e+05 | 57.372 | 56.662 | 0.2142 | 11 | 45 | 82 | 1071 |

### Time series

| Station/series | Rows | Start | End | Duplicate timestamps | Gaps |
| --- | ---: | --- | --- | ---: | ---: |
| Aotizhongxin | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Changping | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Dingling | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Dongsi | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Guanyuan | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Gucheng | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Huairou | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Nongzhanguan | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Shunyi | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Tiantan | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Wanliu | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |
| Wanshouxigong | 35064 | 2013-03-01T00:00:00 | 2017-02-28T23:00:00 | 0 | 0 |

Unique wd values: E, ENE, ESE, N, NE, NNE, NNW, NW, S, SE, SSE, SSW, SW, W, WNW, WSW.

## Reproduce from the SmartSoft root

Generated using Python 3.13.18 and pandas 3.1.1. The local validation environment contains pandas and pytest and their dependencies; this step does not certify installation of the full Step 01 requirements.

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe -m utils.data_inspection
.\.venv\Scripts\python.exe -m pytest -m 'not smoke' -q
.\.venv\Scripts\python.exe -m pytest -m smoke -q
```

Pytest is configured to keep temporary fixture files under `.cache/pytest` within SmartSoft. Source frames are cached in memory and returned as independent copies. Cache keys include file paths, modification times, and sizes.
