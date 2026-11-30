# SmartSoft Step 03.1 — Data quality review

This is a descriptive scientific review, not feature engineering, a training split, or model/threshold selection. All actual observations and pollution peaks remain present. No imputer or scaler was fitted. Existing k=3, 24-hour past-only rolling history, minimum six historical observations, 1.4826 MAD factor, 1e-12 dispersion floor, and three-hour bounded forward fill are unchanged.

## Main findings

- The original rolling counts reproduce exactly: SO2 52.694% and O3 54.788% of rows. These task names refer to the response being predicted; the flags are a union over ten numeric input features, not anomaly rates of SO2/O3 target labels. Neither wd nor the target is included.
- RAIN is 96.070% zero, and 98.356% of its available rolling references have zero MAD. However, RAIN-only rows contribute 6,920 to the SO2 union and 6,891 to the O3 union, about 3% of flagged rows. It is not the main explanation for the total.
- All zero-MAD reference conditions together account for 11.255% of SO2 flagged input cells and 14.311% for O3. Most flagged cells arise with nonzero dispersion. Local changes against short historical references and the multi-feature union are therefore important to review; the flags do not establish measurement error.
- PM2.5, CO, DEWP are the three largest rolling contributors for the SO2 task; SO2 input readings lead for the O3 task. Global-prefix detector rates are also high, with TEMP, DEWP dominating PRSA 3-Sigma counts. This is consistent with a seasonal mismatch of a one-month reference; it is not evidence that half the sensors are failing.
- Across task-specific station/feature descriptors, full-station constant pairs: 0; nonconstant pairs >=99% modal: 0; nonzero rolling MAD windows in (0,1e-9]: 0. Many local historical windows are nonetheless constant or have zero MAD.
- The longest PRSA input outage is CO at Dongsi: 1,517 consecutive hours (2013-06-11T12:00:00 through 2013-08-13T16:00:00). A three-hour forward fill cannot resolve long outages. Missing targets remain unavailable and no flagged rows are removed.

## Methods and denominators

Before-fill missingness includes NaN, normalized AirQuality -200 sentinels, and numerical infinities. PRSA NA tokens were already decoded to NaN by the loader. Percentages use all observed rows in the relevant dataset/station. Targets are not filled. Missing runs are counted separately for each feature/station and split at non-hourly timestamp gaps. A run of L hourly observations occupies L hourly slots; end-minus-start alone would undercount by one hour. Run boundaries adjacent to source edges or gaps are marked in the interval CSVs.

No saved training-fitted global detector references exist. For this review only, 3-Sigma and global Hampel use the **first 30 elapsed days per station** as an explicitly fixed diagnostic reference and score subsequent rows. They never fit on the complete dataset. The prefix may be seasonally unrepresentative or contain unusual events; its results are conditional on that reference, not estimates of sensor-failure rates. This is not a proposed final training split. Full rolling counts reproduce Step 03; method overlaps/count-comparison figures use the common post-reference scope.

3-Sigma uses training-reference mean/population standard deviation; global Hampel uses reference median and 1.4826 × MAD; rolling Hampel uses raw finite past values in [t-24h,t). Missing/insufficient histories are ineligible, not evidence of normality. Flagged rows are the **union of flags over numeric input features**, not the sum of feature counts. Categorical wd and each task's target are excluded from all detectors.

## Anomaly row counts

| Task | Full rolling flagged / all rows | Sigma flagged / post-reference rows | Global Hampel flagged / post-reference rows | Rolling flagged / post-reference rows |
| --- | ---: | ---: | ---: | ---: |
| co | 2,522/9,357 (26.95%) | 3,648/8,637 (42.24%) | 3,461/8,637 (40.07%) | 2,327/8,637 (26.94%) |
| nox | 2,522/9,357 (26.95%) | 3,648/8,637 (42.24%) | 3,461/8,637 (40.07%) | 2,327/8,637 (26.94%) |
| so2 | 221,719/420,768 (52.69%) | 198,785/412,128 (48.23%) | 202,023/412,128 (49.02%) | 216,114/412,128 (52.44%) |
| o3 | 230,530/420,768 (54.79%) | 198,815/412,128 (48.24%) | 202,845/412,128 (49.22%) | 225,355/412,128 (54.68%) |

## Preliminary sequence availability

Counts only; no windows/tensors or lag features are generated. A W-hour soft-sensor nowcasting context uses input rows [t-W+1,t] and target y(t). Every configured feature, including unencoded wd, must be present throughout the context. Only the endpoint target is required; missing historical labels do not discard useful input context. Station boundaries and non-hourly gaps reset continuity. Flags are not exclusions. Counts ignore future split boundaries/embargo/model-specific requirements and are not final training samples. They must not be used for hyperparameter selection.

| Task | Stage | 6h | 12h | 24h | 48h |
| --- | --- | ---: | ---: | ---: | ---: |
| co | before_fill | 7,271 | 7,186 | 7,035 | 6,741 |
| co | after_fill | 7,317 | 7,250 | 7,130 | 6,896 |
| nox | before_fill | 7,325 | 7,244 | 7,088 | 6,795 |
| nox | after_fill | 7,375 | 7,311 | 7,191 | 6,962 |
| so2 | before_fill | 341,066 | 301,754 | 239,972 | 158,256 |
| so2 | after_fill | 389,578 | 383,864 | 373,588 | 355,316 |
| o3 | before_fill | 345,669 | 310,247 | 253,839 | 177,519 |
| o3 | after_fill | 388,233 | 383,170 | 373,750 | 356,362 |

## CO: missingness and anomaly attribution

Rows retained: 9,357. Stations: N/A (one source series). [Complete JSON](co_review.json). Detailed CSV tables are under `tables/co_*.csv`.

| Feature/target | Missing before count (%) | Missing after count (%) | Longest before / after (hours) |
| --- | ---: | ---: | ---: |
| PT08.S1(CO) | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| PT08.S2(NMHC) | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| PT08.S3(NOx) | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| PT08.S4(NO2) | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| PT08.S5(O3) | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| T | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| RH | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| AH | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| CO(GT) (target) | 1,683 (17.9865%) | 1,683 (17.9865%) | 173 / 173 |

Highest missing input rates: PT08.S1(CO) 3.9115%; PT08.S2(NMHC) 3.9115%; PT08.S3(NOx) 3.9115%.

Run-length distributions (exact histograms, binned histograms, and top intervals) are in the JSON; every interval with station, start, end, duration and boundary indicators is in the missing-interval CSV. Per-station CSVs give missing counts/percentages before and after filling for every input and target.

| Numeric input | Full rolling flags | Sigma post-reference flags | Global Hampel post-reference flags | Zero-MAD reference windows (%) | Rolling flags with zero MAD |
| --- | ---: | ---: | ---: | ---: | ---: |
| PT08.S1(CO) | 285 | 3 | 2 | 0 (0.000%) | 0 |
| PT08.S2(NMHC) | 279 | 50 | 33 | 0 (0.000%) | 0 |
| PT08.S3(NOx) | 488 | 41 | 74 | 0 (0.000%) | 0 |
| PT08.S4(NO2) | 401 | 182 | 205 | 0 (0.000%) | 0 |
| PT08.S5(O3) | 339 | 69 | 91 | 0 (0.000%) | 0 |
| T | 424 | 1,177 | 1,189 | 0 (0.000%) | 0 |
| RH | 422 | 0 | 0 | 0 (0.000%) | 0 |
| AH | 1,279 | 2,980 | 2,669 | 0 (0.000%) | 0 |

Most full-scope rolling flags: AH 1,279; PT08.S3(NOx) 488; T 424.

Near-zero descriptors are descriptive only: 0 < raw MAD <= 1e-9 in source units; they do not change detection. Near-constant means a modal finite value fraction >=99%, with more than one unique value. Constant/near-constant and zero-heavy distributions are quantified per station in the constant-features CSV.

Zero-MAD references account for 0/3,917 flagged input cells (0.000%). Nonzero near-zero MAD windows: 0. Full-station constant feature pairs: 0; near-constant pairs by the 99% modal rule: 0. These full-station descriptors differ from locally constant historical windows.

Largest post-reference 3-Sigma feature counts: AH 2,980; T 1,177. See the per-station/month CSV and monthly-rate figure for temporal variation. A first-month reference is not seasonally representative; meteorological departures in later seasons are not proof of sensor errors.


| Method pair, common post-reference scope | Shared flagged rows | Union rows | Row Jaccard |
| --- | ---: | ---: | ---: |
| sigma__hampel | 3,402 | 3,707 | 0.9177 |
| sigma__rolling_hampel | 1,023 | 4,952 | 0.2066 |
| hampel__rolling_hampel | 989 | 4,799 | 0.2061 |

Target maximum 11.9 mg/m³ at 2004-11-23T19:00:00 (station: not supplied) remains present. All rows are retained, target values are unchanged by filling, and no outlier corrections or confirmed-failure labels were created. Sensor failure cannot be established from these flags alone.

![co preliminary diagnostics](figures/co_missingness.png)

![co preliminary diagnostics](figures/co_missing_intervals.png)

![co preliminary diagnostics](figures/co_anomaly_counts.png)

![co preliminary diagnostics](figures/co_mad_influence.png)

![co preliminary diagnostics](figures/co_station_missing_rates.png)

![co preliminary diagnostics](figures/co_time_series.png)

![co preliminary diagnostics](figures/co_monthly_flag_rates.png)


## NOX: missingness and anomaly attribution

Rows retained: 9,357. Stations: N/A (one source series). [Complete JSON](nox_review.json). Detailed CSV tables are under `tables/nox_*.csv`.

| Feature/target | Missing before count (%) | Missing after count (%) | Longest before / after (hours) |
| --- | ---: | ---: | ---: |
| PT08.S1(CO) | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| PT08.S2(NMHC) | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| PT08.S3(NOx) | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| PT08.S4(NO2) | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| PT08.S5(O3) | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| T | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| RH | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| AH | 366 (3.9115%) | 324 (3.4626%) | 76 / 73 |
| NOx(GT) (target) | 1,639 (17.5163%) | 1,639 (17.5163%) | 173 / 173 |

Highest missing input rates: PT08.S1(CO) 3.9115%; PT08.S2(NMHC) 3.9115%; PT08.S3(NOx) 3.9115%.

Run-length distributions (exact histograms, binned histograms, and top intervals) are in the JSON; every interval with station, start, end, duration and boundary indicators is in the missing-interval CSV. Per-station CSVs give missing counts/percentages before and after filling for every input and target.

| Numeric input | Full rolling flags | Sigma post-reference flags | Global Hampel post-reference flags | Zero-MAD reference windows (%) | Rolling flags with zero MAD |
| --- | ---: | ---: | ---: | ---: | ---: |
| PT08.S1(CO) | 285 | 3 | 2 | 0 (0.000%) | 0 |
| PT08.S2(NMHC) | 279 | 50 | 33 | 0 (0.000%) | 0 |
| PT08.S3(NOx) | 488 | 41 | 74 | 0 (0.000%) | 0 |
| PT08.S4(NO2) | 401 | 182 | 205 | 0 (0.000%) | 0 |
| PT08.S5(O3) | 339 | 69 | 91 | 0 (0.000%) | 0 |
| T | 424 | 1,177 | 1,189 | 0 (0.000%) | 0 |
| RH | 422 | 0 | 0 | 0 (0.000%) | 0 |
| AH | 1,279 | 2,980 | 2,669 | 0 (0.000%) | 0 |

Most full-scope rolling flags: AH 1,279; PT08.S3(NOx) 488; T 424.

Near-zero descriptors are descriptive only: 0 < raw MAD <= 1e-9 in source units; they do not change detection. Near-constant means a modal finite value fraction >=99%, with more than one unique value. Constant/near-constant and zero-heavy distributions are quantified per station in the constant-features CSV.

Zero-MAD references account for 0/3,917 flagged input cells (0.000%). Nonzero near-zero MAD windows: 0. Full-station constant feature pairs: 0; near-constant pairs by the 99% modal rule: 0. These full-station descriptors differ from locally constant historical windows.

Largest post-reference 3-Sigma feature counts: AH 2,980; T 1,177. See the per-station/month CSV and monthly-rate figure for temporal variation. A first-month reference is not seasonally representative; meteorological departures in later seasons are not proof of sensor errors.


| Method pair, common post-reference scope | Shared flagged rows | Union rows | Row Jaccard |
| --- | ---: | ---: | ---: |
| sigma__hampel | 3,402 | 3,707 | 0.9177 |
| sigma__rolling_hampel | 1,023 | 4,952 | 0.2066 |
| hampel__rolling_hampel | 989 | 4,799 | 0.2061 |

Target maximum 1479.0 ppb at 2004-12-13T18:00:00 (station: not supplied) remains present. All rows are retained, target values are unchanged by filling, and no outlier corrections or confirmed-failure labels were created. Sensor failure cannot be established from these flags alone.

![nox preliminary diagnostics](figures/nox_missingness.png)

![nox preliminary diagnostics](figures/nox_missing_intervals.png)

![nox preliminary diagnostics](figures/nox_anomaly_counts.png)

![nox preliminary diagnostics](figures/nox_mad_influence.png)

![nox preliminary diagnostics](figures/nox_station_missing_rates.png)

![nox preliminary diagnostics](figures/nox_time_series.png)

![nox preliminary diagnostics](figures/nox_monthly_flag_rates.png)


## SO2: missingness and anomaly attribution

Rows retained: 420,768. Stations: 12. [Complete JSON](so2_review.json). Detailed CSV tables are under `tables/so2_*.csv`.

| Feature/target | Missing before count (%) | Missing after count (%) | Longest before / after (hours) |
| --- | ---: | ---: | ---: |
| PM2.5 | 8,739 (2.0769%) | 4,196 (0.9972%) | 343 / 340 |
| PM10 | 6,449 (1.5327%) | 2,934 (0.6973%) | 343 / 340 |
| NO2 | 12,116 (2.8795%) | 6,576 (1.5629%) | 900 / 897 |
| CO | 20,701 (4.9198%) | 13,501 (3.2087%) | 1517 / 1514 |
| O3 | 13,277 (3.1554%) | 6,702 (1.5928%) | 497 / 494 |
| TEMP | 398 (0.0946%) | 80 (0.0190%) | 7 / 4 |
| PRES | 393 (0.0934%) | 76 (0.0181%) | 7 / 4 |
| DEWP | 403 (0.0958%) | 80 (0.0190%) | 7 / 4 |
| RAIN | 390 (0.0927%) | 72 (0.0171%) | 6 / 3 |
| wd | 1,822 (0.4330%) | 97 (0.0231%) | 13 / 10 |
| WSPM | 318 (0.0756%) | 48 (0.0114%) | 5 / 2 |
| SO2 (target) | 9,021 (2.1439%) | 9,021 (2.1439%) | 457 / 457 |

Highest missing input rates: CO 4.9198%; O3 3.1554%; NO2 2.8795%.

Run-length distributions (exact histograms, binned histograms, and top intervals) are in the JSON; every interval with station, start, end, duration and boundary indicators is in the missing-interval CSV. Per-station CSVs give missing counts/percentages before and after filling for every input and target.

| Numeric input | Full rolling flags | Sigma post-reference flags | Global Hampel post-reference flags | Zero-MAD reference windows (%) | Rolling flags with zero MAD |
| --- | ---: | ---: | ---: | ---: | ---: |
| PM2.5 | 62,927 | 3,546 | 5,159 | 1,133 (0.271%) | 612 |
| PM10 | 51,830 | 3,168 | 4,493 | 1,134 (0.271%) | 662 |
| NO2 | 39,972 | 715 | 1,208 | 2,535 (0.609%) | 1,172 |
| CO | 61,734 | 8,508 | 10,801 | 31,220 (7.614%) | 17,836 |
| O3 | 50,445 | 30,404 | 18,959 | 32,033 (7.685%) | 13,860 |
| TEMP | 17,701 | 149,157 | 145,227 | 469 (0.111%) | 275 |
| PRES | 51,058 | 1,109 | 2,705 | 40 (0.010%) | 29 |
| DEWP | 58,643 | 143,122 | 124,130 | 0 (0.000%) | 0 |
| RAIN | 14,650 | 7,589 | 16,267 | 413,780 (98.356%) | 13,940 |
| WSPM | 23,362 | 5,107 | 14,915 | 448 (0.106%) | 272 |

Most full-scope rolling flags: PM2.5 62,927; CO 61,734; DEWP 58,643.

Near-zero descriptors are descriptive only: 0 < raw MAD <= 1e-9 in source units; they do not change detection. Near-constant means a modal finite value fraction >=99%, with more than one unique value. Constant/near-constant and zero-heavy distributions are quantified per station in the constant-features CSV.

Zero-MAD references account for 48,658/432,322 flagged input cells (11.255%). Nonzero near-zero MAD windows: 0. Full-station constant feature pairs: 0; near-constant pairs by the 99% modal rule: 0. These full-station descriptors differ from locally constant historical windows.

Largest post-reference 3-Sigma feature counts: TEMP 149,157; DEWP 143,122. See the per-station/month CSV and monthly-rate figure for temporal variation. A first-month reference is not seasonally representative; meteorological departures in later seasons are not proof of sensor errors.

RAIN is zero in 96.0702% of finite observations. It flags 14,650 rows, of which 6,920 have no other input flag. The multi-feature union is 221,719; a descriptive union excluding RAIN is 214,799. This is attribution only: RAIN is not removed from detection or features. A majority of dry historical values can make MAD zero even when some rainfall occurred. The 1e-12 floor then makes departures from the historical median easy to flag. Normal rainfall onset can trigger this rule without any sensor failure.

RAIN-only rows account for 3.121% of the full rolling row union. Most flagged rows therefore involve other inputs; zero-heavy RAIN alone does not explain the overall high rate.

| Method pair, common post-reference scope | Shared flagged rows | Union rows | Row Jaccard |
| --- | ---: | ---: | ---: |
| sigma__hampel | 187,379 | 213,429 | 0.8779 |
| sigma__rolling_hampel | 101,874 | 313,025 | 0.3255 |
| hampel__rolling_hampel | 106,496 | 311,641 | 0.3417 |

Target maximum 500.0 µg/m³ at 2014-05-14T16:00:00 (station: Gucheng) remains present. All rows are retained, target values are unchanged by filling, and no outlier corrections or confirmed-failure labels were created. Sensor failure cannot be established from these flags alone.

![so2 preliminary diagnostics](figures/so2_missingness.png)

![so2 preliminary diagnostics](figures/so2_missing_intervals.png)

![so2 preliminary diagnostics](figures/so2_anomaly_counts.png)

![so2 preliminary diagnostics](figures/so2_mad_influence.png)

![so2 preliminary diagnostics](figures/so2_station_missing_rates.png)

![so2 preliminary diagnostics](figures/so2_time_series.png)

![so2 preliminary diagnostics](figures/so2_monthly_flag_rates.png)


## O3: missingness and anomaly attribution

Rows retained: 420,768. Stations: 12. [Complete JSON](o3_review.json). Detailed CSV tables are under `tables/o3_*.csv`.

| Feature/target | Missing before count (%) | Missing after count (%) | Longest before / after (hours) |
| --- | ---: | ---: | ---: |
| PM2.5 | 8,739 (2.0769%) | 4,196 (0.9972%) | 343 / 340 |
| PM10 | 6,449 (1.5327%) | 2,934 (0.6973%) | 343 / 340 |
| SO2 | 9,021 (2.1439%) | 4,730 (1.1241%) | 457 / 454 |
| NO2 | 12,116 (2.8795%) | 6,576 (1.5629%) | 900 / 897 |
| CO | 20,701 (4.9198%) | 13,501 (3.2087%) | 1517 / 1514 |
| TEMP | 398 (0.0946%) | 80 (0.0190%) | 7 / 4 |
| PRES | 393 (0.0934%) | 76 (0.0181%) | 7 / 4 |
| DEWP | 403 (0.0958%) | 80 (0.0190%) | 7 / 4 |
| RAIN | 390 (0.0927%) | 72 (0.0171%) | 6 / 3 |
| wd | 1,822 (0.4330%) | 97 (0.0231%) | 13 / 10 |
| WSPM | 318 (0.0756%) | 48 (0.0114%) | 5 / 2 |
| O3 (target) | 13,277 (3.1554%) | 13,277 (3.1554%) | 497 / 497 |

Highest missing input rates: CO 4.9198%; NO2 2.8795%; SO2 2.1439%.

Run-length distributions (exact histograms, binned histograms, and top intervals) are in the JSON; every interval with station, start, end, duration and boundary indicators is in the missing-interval CSV. Per-station CSVs give missing counts/percentages before and after filling for every input and target.

| Numeric input | Full rolling flags | Sigma post-reference flags | Global Hampel post-reference flags | Zero-MAD reference windows (%) | Rolling flags with zero MAD |
| --- | ---: | ---: | ---: | ---: | ---: |
| PM2.5 | 62,927 | 3,546 | 5,159 | 1,133 (0.271%) | 612 |
| PM10 | 51,830 | 3,168 | 4,493 | 1,134 (0.271%) | 662 |
| SO2 | 68,137 | 992 | 2,037 | 105,546 (25.262%) | 29,604 |
| NO2 | 39,972 | 715 | 1,208 | 2,535 (0.609%) | 1,172 |
| CO | 61,734 | 8,508 | 10,801 | 31,220 (7.614%) | 17,836 |
| TEMP | 17,701 | 149,157 | 145,227 | 469 (0.111%) | 275 |
| PRES | 51,058 | 1,109 | 2,705 | 40 (0.010%) | 29 |
| DEWP | 58,643 | 143,122 | 124,130 | 0 (0.000%) | 0 |
| RAIN | 14,650 | 7,589 | 16,267 | 413,780 (98.356%) | 13,940 |
| WSPM | 23,362 | 5,107 | 14,915 | 448 (0.106%) | 272 |

Most full-scope rolling flags: SO2 68,137; PM2.5 62,927; CO 61,734.

Near-zero descriptors are descriptive only: 0 < raw MAD <= 1e-9 in source units; they do not change detection. Near-constant means a modal finite value fraction >=99%, with more than one unique value. Constant/near-constant and zero-heavy distributions are quantified per station in the constant-features CSV.

Zero-MAD references account for 64,402/450,014 flagged input cells (14.311%). Nonzero near-zero MAD windows: 0. Full-station constant feature pairs: 0; near-constant pairs by the 99% modal rule: 0. These full-station descriptors differ from locally constant historical windows.

Largest post-reference 3-Sigma feature counts: TEMP 149,157; DEWP 143,122. See the per-station/month CSV and monthly-rate figure for temporal variation. A first-month reference is not seasonally representative; meteorological departures in later seasons are not proof of sensor errors.

RAIN is zero in 96.0702% of finite observations. It flags 14,650 rows, of which 6,891 have no other input flag. The multi-feature union is 230,530; a descriptive union excluding RAIN is 223,639. This is attribution only: RAIN is not removed from detection or features. A majority of dry historical values can make MAD zero even when some rainfall occurred. The 1e-12 floor then makes departures from the historical median easy to flag. Normal rainfall onset can trigger this rule without any sensor failure.

RAIN-only rows account for 2.989% of the full rolling row union. Most flagged rows therefore involve other inputs; zero-heavy RAIN alone does not explain the overall high rate.

| Method pair, common post-reference scope | Shared flagged rows | Union rows | Row Jaccard |
| --- | ---: | ---: | ---: |
| sigma__hampel | 187,730 | 213,930 | 0.8775 |
| sigma__rolling_hampel | 110,778 | 313,392 | 0.3535 |
| hampel__rolling_hampel | 115,971 | 312,229 | 0.3714 |

Target maximum 1071.0 µg/m³ at 2013-08-15T23:00:00 (station: Dongsi) remains present. All rows are retained, target values are unchanged by filling, and no outlier corrections or confirmed-failure labels were created. Sensor failure cannot be established from these flags alone.

![o3 preliminary diagnostics](figures/o3_missingness.png)

![o3 preliminary diagnostics](figures/o3_missing_intervals.png)

![o3 preliminary diagnostics](figures/o3_anomaly_counts.png)

![o3 preliminary diagnostics](figures/o3_mad_influence.png)

![o3 preliminary diagnostics](figures/o3_station_missing_rates.png)

![o3 preliminary diagnostics](figures/o3_time_series.png)

![o3 preliminary diagnostics](figures/o3_monthly_flag_rates.png)

## Scientific observations and recommendations

1. Read these rates as rule-trigger rates, not sensor-failure rates. Each reported row flag is a multi-feature union. Different features can trigger on the same row, and a larger set of tested inputs can make the union much higher than any individual rate. The review verifies categorical exclusion, target exclusion, and zero automatic outlier corrections.
2. Distinguish zero MAD from constant history: more than half of historical values at the median can yield zero MAD despite genuine variation. Zero-heavy rainfall, quantization, and persistent regimes can trigger the tiny numerical floor. Use the measured per-feature zero-MAD and constant-window counts to identify this mechanism rather than assuming every flag is an extreme concentration.
3. Short historical windows can also flag genuine regime shifts and pollution episodes. The reference bands and raw retained series make that visible. Without calibration records, maintenance logs, validated co-located measurements, or other independent evidence, do not label these events confirmed sensor failures or delete them. NIST distinguishes outlier identification from deciding how to accommodate an observation: [NIST outlier guidance](https://itl.nist.gov/div898/handbook/eda/section3/eda35h.htm).
4. Keep current thresholds and flag-only behavior for this review. After a separate approved chronological split exists, assess detector behavior using training-only evidence and scientific sensor context; do not select thresholds or window lengths from these full-data diagnostics. The fixed one-month global-detector reference is seasonally limited and is not a production recommendation.
5. Long missing runs cannot be repaired by a three-hour causal fill. Preserve missing-label context and masks; review station outages and feature-specific missingness before defining future sample-admissibility rules. Sequence counts here are completeness upper bounds under an explicit same-hour target convention, not model-ready examples or a recommendation for any window.

## Reproduce from the SmartSoft root

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe -m utils.data_quality_review
.\.venv\Scripts\python.exe -m pytest -q
```

Source CSV SHA256 hashes are verified unchanged. No raw dataset, preprocessing thresholds, feature lists, imputation/scaling parameters, or model implementation is changed by this review.
