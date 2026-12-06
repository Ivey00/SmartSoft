# Final thermal dataset architecture, storage and scientific review

Date: 2026-12-05. Branch remains `master`. No branch switch, commit, push, firmware change, gas-model change, frontend change, preprocessing or model training was performed. **The six-hour experiment has not started.**

## Findings and delivered architecture

The old `datasets/thermal_monitoring/reports/smoke_test_example_rows.csv` is a **simplified diagnostic export** containing four selected hardware measurements. It is not the raw acquisition schema. The actual original recording contains **43 columns**, including **all ten available hardware candidate features, each populated in all 60 rows**. GPU temperature and fan speed were separate all-missing columns. The original target was present in 58/60 rows; two startup rows were disconnected. Accepted humidity was absent in all 60 rows, with original RH preserved separately.

The full original recording was inspected using `csv.DictReader` and Pandas. Exact field sizes, inferred dtypes, missing counts, distinct values and example values are saved in [original_dataset_inspection.json](original_dataset_inspection.json), [column_storage_and_quality.csv](column_storage_and_quality.csv), and [dataset_architecture_review.json](dataset_architecture_review.json). **All 17 pre-existing raw/audit files were verified unchanged by SHA-256.** No original file was rewritten, compacted in place or deleted.

New sessions use a **38-column compact CSV** with all ten hardware inputs, the physical target, independent humidity validation, timing, explicit quality flags and audit references. Verbose payloads and raw hardware evidence are separate. The manifest contains explicit input/target/auxiliary/excluded roles so future training cannot accidentally select supervision fields merely because they are numeric.

Changed/added files are confined to this module: collector/scheduling, subscriber reception handling, hardware timing, storage, configuration, README, tests, `review_dataset.py` and `reports/`. New real session files are in the dedicated existing raw directory. Root shared code/configuration and dependency files were left as found in this turn.

## Exact storage attribution

Original CSV: **3,469,130 bytes / 60 rows**. Optimized CSV: **28,732 bytes / 60 rows**, a **99.1718% reduction** (120.74 times smaller), preserving all ten candidate hardware values. The whole original session including its sidecars was 3,578,796 bytes; the whole optimized session including all audit/summary files is **178,617 bytes**.

Exact UTF-8 byte attribution counts each field's CSV escaping and header, with commas/CRLF accounted separately:

| Original column | Encoded field bytes | Share of original CSV |
| --- | --- | --- |
| `hardware_raw` | 3,408,008 | 98.2381% |
| `feature_sources` | 32,355 | 0.9327% |
| `raw_payload_base64` | 5,818 | 0.1677% |
| `session_id` | 2,170 | 0.0626% |
| `hardware_sampled_at` | 1,459 | 0.0421% |
| `hardware_started_at` | 1,459 | 0.0421% |
| `timestamp` | 1,449 | 0.0418% |
| `validation_errors` | 1,413 | 0.0407% |

The principal cause is **`hardware_raw`: 3,408,008 bytes**, or **98.2381%**. Every row repeated 173 verbose sensor leaves, including names, paths, IDs, types, units, raw/parsed values and excluded sensors. `feature_sources` repeated the same mapping every row; MQTT bytes duplicated the existing event journal. This is serialization/audit duplication, not evidence of absent numerical features. Original commas/line endings account for 2,684 additional bytes; the per-column table includes every field and reconciles exactly to file size.

New hardware records store raw value vectors and references to durable sensor dictionaries; source/mapping profiles are registered once per distinct version. Compressed audit streams are incremental and lossless for the acquired sensor-leaf representation. All 60 hardware records were decoded and every referenced LHM candidate feature reconstructed to the recorded numeric value. Sensor context, optional/unselected/excluded leaves, units, raw invalid values, errors and acquisition timestamps are retained. This does not claim byte-for-byte archival of unused HTTP UI fields.

The final run has 2 schema versions and 1 source profile. The schema change was an actual NVMe Write Rate unit transition between KB/s and MB/s; preserving both versions retains correct raw units. Dictionary/version overhead can grow if sensors, units or mappings change. MQTT audit contains **61 original receptions**, including the extra message outside the 60 accepted CSV ticks; every accepted label resolves to a unique event. Raw MQTT bytes are stored once in audit, with selected raw RH additionally retained in the compact CSV as requested.

| Optimized session component | Actual bytes |
| --- | --- |
| `.audit_manifest.json` | 124,736 |
| `.csv` | 28,732 |
| `.hardware.jsonl.gz` | 12,737 |
| `.log` | 280 |
| `.metadata.json` | 6,827 |
| `.mqtt.jsonl.gz` | 2,920 |
| `.quality.json` | 2,385 |

Only compact CSV columns should be loaded for normal EDA/training preparation. Audit decoding is available separately for investigation; no audit JSON blob is embedded in the CSV.

## Complete final CSV schema

Ordered fields, actual Pandas-inferred types and missing counts in the final real recording:

| Order | Column | Inferred dtype | Missing | Role |
| --- | --- | --- | --- | --- |
| 1 | `timestamp` | str | 0/60 | Temporal/identity metadata; not automatic input |
| 2 | `elapsed_seconds` | float64 | 0/60 | Temporal/identity metadata; not automatic input |
| 3 | `session_id` | str | 0/60 | Temporal/identity metadata; not automatic input |
| 4 | `cpu_usage_pct` | float64 | 0/60 | Candidate hardware input |
| 5 | `cpu_temperature_c` | float64 | 0/60 | Candidate hardware input |
| 6 | `cpu_package_power_w` | float64 | 0/60 | Candidate hardware input |
| 7 | `cpu_cores_power_w` | float64 | 0/60 | Candidate hardware input |
| 8 | `cpu_platform_power_w` | float64 | 0/60 | Candidate hardware input |
| 9 | `cpu_frequency_mhz` | float64 | 0/60 | Candidate hardware input |
| 10 | `cpu_voltage_v` | float64 | 0/60 | Candidate hardware input |
| 11 | `gpu_usage_pct` | float64 | 0/60 | Candidate hardware input |
| 12 | `ram_usage_pct` | float64 | 0/60 | Candidate hardware input |
| 13 | `storage_temperature_c` | float64 | 0/60 | Candidate hardware input |
| 14 | `temperature_c` | float64 | 0/60 | Physical target |
| 15 | `humidity_pct` | float64 | 60/60 | Auxiliary; not mandatory input |
| 16 | `raw_humidity` | float64 | 0/60 | Auxiliary; not mandatory input |
| 17 | `sensor_status` | str | 0/60 | Quality/supervision; exclude from predictors |
| 18 | `validation_errors` | str | 0/60 | Quality/supervision; exclude from predictors |
| 19 | `sensor_age_ms` | float64 | 0/60 | Quality/supervision; exclude from predictors |
| 20 | `hardware_status` | str | 0/60 | Quality/supervision; exclude from predictors |
| 21 | `mqtt_received_at` | str | 0/60 | Temporal/identity metadata; not automatic input |
| 22 | `hardware_started_at` | str | 0/60 | Temporal/identity metadata; not automatic input |
| 23 | `hardware_sampled_at` | str | 0/60 | Temporal/identity metadata; not automatic input |
| 24 | `synchronization_delta_ms` | float64 | 0/60 | Temporal/identity metadata; not automatic input |
| 25 | `http_duration_ms` | float64 | 0/60 | Temporal/identity metadata; not automatic input |
| 26 | `mqtt_wait_ms` | float64 | 0/60 | Temporal/identity metadata; not automatic input |
| 27 | `sampling_trigger` | str | 0/60 | Quality/supervision; exclude from predictors |
| 28 | `schedule_lag_ms` | float64 | 0/60 | Temporal/identity metadata; not automatic input |
| 29 | `clock_adjustment_ms` | float64 | 0/60 | Temporal/identity metadata; not automatic input |
| 30 | `timestamp_consistent` | bool | 0/60 | Quality/supervision; exclude from predictors |
| 31 | `uptime_ms` | int64 | 0/60 | Temporal/identity metadata; not automatic input |
| 32 | `mqtt_sequence` | int64 | 0/60 | Audit reference; exclude from predictors |
| 33 | `hardware_audit_id` | int64 | 0/60 | Audit reference; exclude from predictors |
| 34 | `provenance_id` | str | 0/60 | Audit reference; exclude from predictors |
| 35 | `esp32_restart` | bool | 0/60 | Quality/supervision; exclude from predictors |
| 36 | `mqtt_retained` | bool | 0/60 | Quality/supervision; exclude from predictors |
| 37 | `mqtt_connected` | bool | 0/60 | Quality/supervision; exclude from predictors |
| 38 | `mqtt_subscribed` | bool | 0/60 | Quality/supervision; exclude from predictors |

All timestamps are actual host UTC ISO 8601 values; use `parse_dates` when reading with Pandas. Nullable target/feature columns may infer a different numeric dtype in a session with missing observations. `raw_humidity` is preserved JSON text in CSV; in this recording every raw value is numeric and Pandas therefore infers float64. Use the event journal/or `keep_default_na=False` for literal forensic distinctions such as JSON `null`.

`provenance_id` selects the manifest's source/mapping profile; `hardware_audit_id` selects a hardware record; `mqtt_sequence` selects a message, all scoped to `session_id`. **The ten explicitly listed hardware candidates are the only automatic candidate-input whitelist.** Target values, raw humidity, flags, errors, target age, availability, timing, uptime and audit IDs are not automatic predictors. Future time-based features require a separate, explicitly reviewed feature-engineering step.

GPU temperature and CPU fan speed are unavailable and documented in the manifest and feature-availability summary; they are **not** filled with artificial zeros. CPU Memory Power is excluded as known constant zero, with its raw evidence preserved in hardware audit. Genuine observed zero load from other sensors remains a valid measurement.

## Feature availability and scientific quality

| Candidate hardware feature | Available | Missing | Observed minimum | Observed maximum | Distinct values |
| --- | --- | --- | --- | --- | --- |
| `cpu_usage_pct` | 60/60 (100%) | 0 | 4.0 | 25.3 | 51 |
| `cpu_temperature_c` | 60/60 (100%) | 0 | 40.3 | 70.7 | 54 |
| `cpu_package_power_w` | 60/60 (100%) | 0 | 3.3 | 27.5 | 46 |
| `cpu_cores_power_w` | 60/60 (100%) | 0 | 0.6 | 23.4 | 47 |
| `cpu_platform_power_w` | 60/60 (100%) | 0 | 11.5 | 43.7 | 49 |
| `cpu_frequency_mhz` | 60/60 (100%) | 0 | 995.55 | 3365.0099999999998 | 57 |
| `cpu_voltage_v` | 60/60 (100%) | 0 | 0.644 | 1.36 | 53 |
| `gpu_usage_pct` | 60/60 (100%) | 0 | 1.5 | 7.4 | 24 |
| `ram_usage_pct` | 60/60 (100%) | 0 | 48.4 | 50.7 | 16 |
| `storage_temperature_c` | 60/60 (100%) | 0 | 55.0 | 58.0 | 4 |

- Physical DHT11 temperature: **60/60 accepted labels, 100%**, observed range **36.2 to 41.9 C**. Acceptance is a software validation result, not a calibrated accuracy claim.
- No accepted-target missing, invalid, stale, duplicate or disconnected rows in the final test. All 60 required hardware observations are present for each of the ten candidates. No automatic outlier removal was applied.
- Humidity: **60/60 accepted humidity values missing** and **60 `HUMIDITY_INVALID` flags**; raw RH was **15.0 to 19.0%**, preserved in all rows and in the raw message journal. Existing bounds remain 20-90% RH and 0-50 C. Invalid auxiliary humidity did **not** invalidate temperature labels. MQTT invalid-message counts can include auxiliary failures; they must not be mistaken for the target INVALID-row count.
- Genuine peaks/low-RH values remain evidence for review, not confirmed sensor failures. Check the actual device datasheet, calibration, thermal bias, placement and ambient conditions. No validation threshold was tuned to these diagnostics.
- CPU temperature is Core Average; frequency is the mean of ten actual core clocks, excluding bus speed. GPU usage is one discovered D3D 3D-engine load, not whole-GPU utilization. Storage temperature is NVMe composite temperature. Source attribution verifies the real LHM readings; no substitute zeros were used.
- These are preliminary diagnostics, not training/test samples or model accuracy evidence. Shared regression tests ran during the smoke period; workload was not a controlled experimental protocol. Do not infer a causal response curve or select hyperparameters from this recording.

## Synchronization investigation and improvement

The old mean delta of **1632.517 ms** came primarily from the fixed PC sampling phase relative to approximately two-second MQTT publications. At HTTP request start, the latest message was already **1615.879 ms old**. HTTP itself averaged **17.100 ms**; scheduling lag averaged only **0.675 ms**. This combination strongly supports a publication/selection phase offset, rather than slow HTTP, as the cause. The raw reception interval distribution is retained in the JSON report.

| Timing measure (ms, mean) | Original | Optimized |
| --- | --- | --- |
| MQTT age at HTTP request start | 1615.879 | 6.633 |
| HTTP acquisition duration (UTC) | 17.100 | 15.267 |
| HTTP completion minus reception | 1632.517 | 21.900 |
| Scheduling lag (new includes bounded phase wait) | 0.675 | 6.542 |

New completion/reception delta: **min 12.0, median 22.0, mean 21.9, p95 29.0, max 41.0 ms**. Mean reduction: **98.659%**. Row intervals averaged **1.999559 seconds** (range 1.967-2.017 seconds). There were **0 timestamp inconsistencies, 0 skipped ticks and 0 deadline overruns**.

The collector now uses bounded first-message warmup, then follows **actual host MQTT reception phase** and starts hardware acquisition near each new event. It waits at most 0.25 seconds per expected tick; when MQTT is unavailable, the independent monotonic watchdog keeps collecting hardware and explicit statuses. Processing duration is not added to the publication interval. The nominal cap is ceil(duration/interval), so counts are preliminary and publisher drift/outages may reduce them.

A causal eligibility cutoff is captured immediately after hardware sampling and **before audit disk I/O**. An explicit regression test verifies that a message arriving during audit persistence cannot retroactively label an earlier acquisition. Candidate messages are never selected from the future relative to the recorded cutoff. The most recent eligible raw event is retained even when invalid, with no replacement by an older valid label. Duplicate/stale/disconnected observations remain flagged, not removed.

Host reception, HTTP start/completion and row decision time are distinct recorded events. ESP32 uptime is not UTC; actual DHT11 sensing time and LHM cached sensor age remain unknown. The 21.9 ms result is **host-side synchronization**, not a claim that two physical sensors sampled simultaneously. No artificial timestamps, interpolation or fabricated sensor values were introduced. Recording duration starts after a separately recorded bounded warmup (2.228 seconds in this test).

## Verification results

- **51 acquisition tests passed** (0 failures), including storage/schema changes, complete candidate whitelist, lossless raw-leaf reconstruction, source/schema transitions, causal phase alignment, fresh/stale/retained/duplicate/invalid samples, missing optional sensors, outages, automatic termination, interruption, cleanup and the audit-I/O causality edge case. See [acquisition_tests.xml](acquisition_tests.xml).
- **240 existing shared tests passed**, 0 failures, in 123.82 seconds; no shared application code was edited. Initial rerun had 239 passes and one Windows path-length failure caused by a long temporary-directory name. Rerunning with `--basetemp=.cache/pytest` resolved it. This was reported and not hidden or bypassed by editing the test.
- `pip check`: **No broken requirements found**. Compilation and whitespace validation were checked separately.
- Real final two-minute test: **COMPLETE**, 120-second recording, 60 rows and 60 valid labels. MQTT interruptions **0**, HTTP interruptions **0**, failed HTTP requests **0**. All CSV audit references resolve; accepted message sequences are unique and causal.
- Separate short real KeyboardInterrupt test: session `thermal_20261205T160056_ccca3bfe0b89`, **INTERRUPTED** with 1 durable row; finalized compressed audits were decoded successfully and counts matched metadata. This was an interruption verification, not another two-minute acquisition or a six-hour run.
- Previous raw/audit files: **17/17 SHA-256 checks unchanged**. See [verification_results.json](verification_results.json).

## Six-hour storage estimate

At the observed cadence and sizes, for 10,800 theoretical rows:

- Compact CSV: **5,171,760 bytes** (about 5.17 MB).
- Hardware audit: about **2.29 MB**; MQTT audit about **0.53 MB**.
- Observed manifest/summary/log overhead: **134,228 bytes**; additional schema/source versions or outages can increase it.
- Total projection including audit: **8,124,248 bytes**, approximately **8.12 MB** (7.75 MiB), compared with roughly **624.44 MB for the old CSV alone**.

This separates per-record streams from observed fixed dictionary/summary overhead instead of multiplying the whole two-minute manifest 180 times. Compression ratios, sensor/unit changes and error logs can vary. Keep at least 50 MB of additional free space with operational headroom for this experiment, plus the unchanged earlier recordings; the estimate is not a disk guarantee. Existing notes describing the old ~0.62 GB CSV apply to the old schema.

## Five actual complete optimized rows

[Download the five complete rows](optimized_dataset_five_rows.csv). Every column from the acquisition CSV is present, including all ten hardware candidate features:

```csv
timestamp,elapsed_seconds,session_id,cpu_usage_pct,cpu_temperature_c,cpu_package_power_w,cpu_cores_power_w,cpu_platform_power_w,cpu_frequency_mhz,cpu_voltage_v,gpu_usage_pct,ram_usage_pct,storage_temperature_c,temperature_c,humidity_pct,raw_humidity,sensor_status,validation_errors,sensor_age_ms,hardware_status,mqtt_received_at,hardware_started_at,hardware_sampled_at,synchronization_delta_ms,http_duration_ms,mqtt_wait_ms,sampling_trigger,schedule_lag_ms,clock_adjustment_ms,timestamp_consistent,uptime_ms,mqtt_sequence,hardware_audit_id,provenance_id,esp32_restart,mqtt_retained,mqtt_connected,mqtt_subscribed
2026-12-05T14:56:17.361Z,0.050483,thermal_20261205T155615_362e117a333c,6.7,41.2,3.6,0.7,15.2,1224.53,0.664,2.5,48.5,55.0,36.2,,19.0,VALID,"[""HUMIDITY_INVALID""]",58.19399998290464,VALID,2026-12-05T14:56:17.303Z,2026-12-05T14:56:17.315Z,2026-12-05T14:56:17.344Z,41.0,28.86930000386201,0.015700003132224083,MQTT_ALIGNED,4.383799998322502,0.5171182565391064,True,2516226,1,1,b366be804493624522fd6560df7ab28ccba84f5ff847c92572558397f93fc4b0,False,False,True,True
2026-12-05T14:56:19.328Z,2.017262,thermal_20261205T155615_362e117a333c,10.8,40.7,6.5,3.4,19.6,1085.16,0.711,4.7,48.5,55.0,36.2,,18.0,VALID,"[""HUMIDITY_INVALID""]",25.32059999066405,VALID,2026-12-05T14:56:19.302Z,2026-12-05T14:56:19.307Z,2026-12-05T14:56:19.325Z,23.0,18.562600016593933,3.5503999970387667,MQTT_ALIGNED,4.057699989061803,0.738625880330801,True,2518226,2,2,b366be804493624522fd6560df7ab28ccba84f5ff847c92572558397f93fc4b0,False,False,True,True
2026-12-05T14:56:21.328Z,4.017797,thermal_20261205T155615_362e117a333c,4.4,40.3,3.3,0.6,13.8,1124.9699999999998,0.724,2.6,48.5,55.0,36.2,,19.0,VALID,"[""HUMIDITY_INVALID""]",26.359799987403676,VALID,2026-12-05T14:56:21.302Z,2026-12-05T14:56:21.306Z,2026-12-05T14:56:21.325Z,23.0,19.596300000557676,3.242299979319796,MQTT_ALIGNED,3.6239000037312508,0.2034258795902133,True,2520226,3,3,b366be804493624522fd6560df7ab28ccba84f5ff847c92572558397f93fc4b0,False,False,True,True
2026-12-05T14:56:23.333Z,6.022412,thermal_20261205T155615_362e117a333c,10.4,41.4,6.2,3.1,18.0,1055.28,0.664,3.6,48.5,56.0,36.2,,19.0,VALID,"[""HUMIDITY_INVALID""]",30.25010001147166,VALID,2026-12-05T14:56:23.302Z,2026-12-05T14:56:23.313Z,2026-12-05T14:56:23.331Z,29.0,18.013900000369176,10.570499987807125,MQTT_ALIGNED,10.98759999149479,0.5881018878426403,True,2522226,4,4,b366be804493624522fd6560df7ab28ccba84f5ff847c92572558397f93fc4b0,False,False,True,True
2026-12-05T14:56:25.329Z,8.018986,thermal_20261205T155615_362e117a333c,17.2,49.3,16.0,12.5,29.3,2140.47,1.129,2.2,48.6,56.0,36.2,,19.0,VALID,"[""HUMIDITY_INVALID""]",25.473699992289767,VALID,2026-12-05T14:56:25.304Z,2026-12-05T14:56:25.313Z,2026-12-05T14:56:25.327Z,23.0,13.960900017991662,10.52829998661764,MQTT_ALIGNED,10.82910000695847,0.014253397239372134,True,2524226,5,5,b366be804493624522fd6560df7ab28ccba84f5ff847c92572558397f93fc4b0,False,False,True,True
```

The complete original optimized CSV remains at `C:\Users\pc dell\Documents\MTI\Smart Sensors\Project-smart-sensors\SmartSoft\datasets\thermal_monitoring\raw\thermal_20261205T155615_362e117a333c.csv`. Metadata, audits and manifest share its session basename. These are real readings, not regenerated or synthetic examples.

## Before starting the approved six-hour experiment

**Sensor placement is not yet recorded.** Fill the `sensor_placement` entry in `config.yaml` with measured exhaust location, distance/orientation, mounting and ambient setup. Keep the sensor and PC geometry consistent and document workload/ambient changes. The software does not infer or fabricate placement information. Verify the DHT11's low-RH behavior and calibration; preserve existing raw evidence rather than silently changing bounds.

After review and explicit approval, from the SmartSoft project root:

```powershell
Set-Location .\smart-soft-saas-backend\thermal_monitoring
..\..\.venv\Scripts\python.exe data_collector.py --duration-hours 6
```

Stop with **Ctrl+C once**, wait for the metadata summary, and leave the PC powered/awake for an uninterrupted session. No six-hour process is running. No preprocessing, model training or frontend integration was performed.
