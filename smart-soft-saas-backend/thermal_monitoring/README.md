# Thermal monitoring: compact data and traceable raw evidence

This module acquires ESP32/DHT11 temperature labels and independent PC hardware readings. It does not train models, modify firmware, or change the gas/CO2 app. The original discovery script remains in `discover_sensors_original.py`. Existing recordings are immutable; schema version 2 applies to new sessions only.

## Hardware and software

Use the existing ESP32 Dev Module/DHT11 wiring (GPIO4 and 10 kOhm pull-up), working firmware and Wi-Fi configuration. Mosquitto subscribes locally at `localhost:1883`, topic `smartsoft/sensors/dht11`, with an approximately two-second publisher cadence. Enable LibreHardwareMonitor's web server at `http://localhost:8085/data.json` (typically Options > Remote Web Server > Run, port 8085). Missing hardware permissions/sensors are reported rather than replaced by zeros.

From PowerShell, inspect the broker with `Get-Service -Name mosquitto`. Start an installed stopped service from an administrator terminal with `Start-Service -Name mosquitto`; alternatively run `& 'C:\Program Files\mosquitto\mosquitto.exe' -v` in a separate terminal using the existing broker configuration. Avoid starting a second broker on the same port. No MQTT commands are published by this module. Keep credentials out of config/datasets; authenticated remote brokers need a credential provider, which is not implemented for this local experiment.

Dependencies already exist in the root `.venv`: paho-mqtt 2.x, requests, psutil and PyYAML; Pandas is used by the read-only review command. Root `requirements.txt` and lock file declare them. Paho callback API VERSION2 is used, with bounded automatic reconnect delay of 1 to 30 seconds. HTTP/MQTT failure handling is independent.

## Record sensor placement before the full experiment

Edit `sensor_placement` in `config.yaml` with the **actual**, measured setup: which exhaust, distance from outlet, position/orientation, sensor height, mounting, whether the PC is on a desk/stand, and how ambient temperature/humidity are measured (or state unavailable). A photo/reference ID can be included. The current value explicitly says **not recorded**; proximity or distance cannot be inferred from the data.

Keep PC position, exhaust clearance, DHT11 orientation/distance and mounting consistent throughout a session. Record any move or ambient/workload change in experiment notes and start a new session when the setup changes materially. This is essential for interpreting an exhaust-air soft sensor. Do not describe the DHT11 as a calibrated exhaust thermometer without checking placement, calibration, response lag and measurement uncertainty.

## Windows PowerShell commands

From the SmartSoft root, activation is optional:

```powershell
Set-Location .\smart-soft-saas-backend\thermal_monitoring
..\..\.venv\Scripts\python.exe discover_sensors.py
..\..\.venv\Scripts\python.exe data_collector.py --duration-minutes 2
```

After reviewing results and explicitly approving the long experiment:

```powershell
..\..\.venv\Scripts\python.exe data_collector.py --duration-hours 6
```

With the environment activated, the same scripts work as `python discover_sensors.py` and `python data_collector.py --duration-hours 6`. Stop with **Ctrl+C once**, then wait for the final metadata summary. Automatic completion uses a monotonic duration of 21,600 seconds after bounded subscription warmup. Keep the terminal open and the PC powered/awake. The six-hour run is not launched by discovery, tests or the review tool.

Duration and interval can be overridden with `--duration-minutes`, `--duration-hours`, `--interval-seconds`; a separate YAML can be passed with `--config`. Default interval is 2 seconds, freshness 5 seconds, startup wait at most 3 seconds, and per-tick phase wait at most 0.25 seconds. Validation ranges are recorded in metadata. No interpolation, scaling, smoothing or learned anomaly filtering happens during collection.

## Version 2 storage layout

Each unique session under `datasets/thermal_monitoring/raw/` has:

| File | Contents |
| --- | --- |
| `.csv` | Compact measurements and required timing/quality/audit references; no embedded hardware JSON or MQTT bytes |
| `.hardware.jsonl.gz` | Compressed, incrementally flushed hardware records: ID, schema reference, raw values, source-profile reference, timestamps, acquisition duration, errors and validation details |
| `.mqtt.jsonl.gz` | Every received MQTT message, including messages between CSV ticks: original payload bytes as base64, parse results, raw values, reception times and flags |
| `.audit_manifest.json` | Sensor definitions/context/units and source/mapping profiles, stored once per distinct schema/profile; CSV field roles and unavailable/excluded sensors |
| `.metadata.json` | Configuration/placement, UTC start/end, actual duration, completion, row/quality counts, feature availability, interruption/timing summaries and audit references |
| `.quality.json`, `.log` | Final quality counters and connection/error log |

CSV rows join hardware records by `hardware_audit_id`, MQTT records by `mqtt_sequence`, and mapping/source profiles by `provenance_id`, all scoped to `session_id`. Schema dictionaries are durably written **before** records reference them. Unavailable observations are explicit empty fields. Raw evidence is retained, with repeated names/paths/IDs factored into dictionaries and JSON compressed losslessly. Different physical units can create distinct schema versions (the live test observed an NVMe throughput unit changing between KB/s and MB/s). Previous `.csv`/`.mqtt.jsonl` recordings remain unchanged in their original format.

`storage.read_events(path)` reads finalized gzip JSONL; `storage.restore_hardware(record, manifest)` reconstructs all original discovered sensor leaves, including non-selected/excluded sensors and invalid/missing raw values. The parser limits accepted sensor JSON to 4096 bytes; oversized invalid payloads retain the existing explicit truncation flag and original length in audit. Normal live packets were not truncated. The format archives the discovered sensor-leaf representation with full context, not byte-for-byte HTTP response bodies or LHM's unused UI fields.

CSV rows and audit records are flushed and fsynced incrementally. Gzip sync-flush preserves completed deflate blocks, with a final gzip footer on graceful close. A forced process kill/power loss can leave `RUNNING` metadata and an unfinished gzip stream: forensic recovery must handle a missing footer rather than silently discarding readable records. Standard `read_events` deliberately requires a valid completed gzip file. Ctrl+C closes the streams and writes finalized metadata.

## CSV schema and field roles

The authoritative ordered schema is `storage.FIELDS`; the complete measured schema and per-column types/sizes are also in `reports/dataset_architecture_review.json` and `reports/column_storage_and_quality.csv`.

**Candidate model inputs (ten only):**

`cpu_usage_pct`, `cpu_temperature_c`, `cpu_package_power_w`, `cpu_cores_power_w`, `cpu_platform_power_w`, `cpu_frequency_mhz`, `cpu_voltage_v`, `gpu_usage_pct`, `ram_usage_pct`, `storage_temperature_c`.

**Target:** `temperature_c` (physical DHT11). **Auxiliary:** `humidity_pct`, `raw_humidity`. Humidity must remain optional; a complete DHT11 failure removes temperature and humidity together.

**Temporal metadata:** `timestamp`, `elapsed_seconds`, `session_id`, `mqtt_received_at`, `hardware_started_at`, `hardware_sampled_at`, `synchronization_delta_ms`, `http_duration_ms`, `mqtt_wait_ms`, `schedule_lag_ms`, `clock_adjustment_ms`, `uptime_ms`.

**Supervision/availability/audit fields:** `sensor_status`, `validation_errors`, `sensor_age_ms`, `hardware_status`, `sampling_trigger`, `timestamp_consistent`, `mqtt_sequence`, `hardware_audit_id`, `provenance_id`, `esp32_restart`, `mqtt_retained`, `mqtt_connected`, `mqtt_subscribed`.

Use the explicit `CANDIDATE_FEATURES` whitelist and manifest roles in future work. Numeric dtype alone does **not** identify model predictors. Target values, raw humidity, validation flags, sensor availability, uptime and timing/audit identifiers must not automatically become predictors. No feature engineering/model pipeline is implemented here.

GPU temperature and CPU-context fan speed were unavailable on this machine; they are documented in the manifest/metadata instead of filling CSV columns with zeros. CPU Memory Power is excluded because it is known constant 0 W; its raw sensor evidence remains in hardware audit. Genuine zero load/power values in other sensors are allowed. CPU temperature is the discovered Core Average; frequency is the arithmetic mean of actual core clocks, excluding bus speed. GPU usage is the discovered D3D 3D-engine load, not total GPU utilization. RAM is physical RAM, not virtual-memory load. Actual CPU/RAM/frequency psutil fallbacks are attributed separately; no power/temperature/fan values are invented on HTTP failure.

Read the compact CSV with `pd.read_csv(path, parse_dates=['timestamp','mqtt_received_at','hardware_started_at','hardware_sampled_at'])`. Blank numeric entries become missing values. For forensic inspection of raw JSON text such as literal `null`, use `keep_default_na=False` or the audit journal; this is a loading choice, not an instruction to impute values.

## Validation and synchronization

Temperature and humidity are validated independently: default DHT11 acceptance bounds remain 0-50 C and 20-90% RH. Invalid humidity stays in `raw_humidity` and the MQTT audit with `HUMIDITY_INVALID`, while a fresh valid temperature remains an accepted target. A `VALID` status means software acceptance, **not** calibration proof. Hardware plausibility bounds are fixed engineering checks, not fitted anomaly thresholds. Investigate peaks and out-of-range values scientifically rather than declaring sensor failure.

`MISSING`, `INVALID`, `DISCONNECTED`, `STALE` and `DUPLICATE` rows remain recorded with empty accepted targets and raw message audit references. Uptime/reception detects duplicates; an uptime decrease indicates a possible restart or timer wrap. Retained MQTT messages have unknown historical age and are never treated as fresh. Stale status can take precedence over disconnection; separate transport flags preserve both facts. Humidity validation failures contribute to invalid-message counts, even when target status is VALID.

The old fixed PC timer had an approximately 1.6-second phase offset relative to two-second ESP32 publications. It was not a 1.6-second HTTP request. New sessions wait briefly for the first live reception, then trigger HTTP near each new publication. A bounded phase wait tracks small publisher drift using **actual reception time**, rather than adding request/processing duration to each interval. If MQTT stops, the independent monotonic watchdog continues collecting hardware and explicit missing/stale/duplicate flags. Acquisition never waits indefinitely for MQTT and never generates catch-up duplicate rows. Warmup duration is separately recorded and is not counted as recording time. There are at most `ceil(duration/interval)` CSV rows; publisher drift, slow requests and outages can reduce counts, so 10,800 is theoretical.

The row timestamp is actual host decision time after hardware acquisition; received-at and HTTP start/completion are separately recorded. Only MQTT events received by that cutoff are eligible. `synchronization_delta_ms` is HTTP completion UTC minus MQTT reception UTC; `sensor_age_ms` uses monotonic reception age. Neither measures unknown physical DHT11 sampling time or the age of LHM's cached readings. No timestamp is backdated or artificially shifted. No future-nearest match, interpolation or stale-label reuse is used. Wall-clock shifts are flagged against monotonic elapsed time.

## Review and tests

From SmartSoft root:

```powershell
.\.venv\Scripts\python.exe -m pytest smart-soft-saas-backend\thermal_monitoring\tests -q
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe smart-soft-saas-backend\thermal_monitoring\review_dataset.py --baseline datasets\thermal_monitoring\raw\thermal_20261205T153736_ff91a9288302.csv --session datasets\thermal_monitoring\raw\thermal_20261205T155615_362e117a333c.csv
```

The read-only review verifies exact CSV byte attribution, per-column types/missing counts, real audit reconstruction, causal matching, unique accepted message references and storage projections. It writes reports in this module and leaves input recordings unchanged. The example `datasets/thermal_monitoring/reports/smoke_test_example_rows.csv` was an intentionally abbreviated diagnostic export. The new `reports/optimized_dataset_five_rows.csv` includes **every** compact CSV column and all ten hardware features.

Troubleshooting: check Mosquitto/topic/ESP32 when MQTT is down; check LHM's enabled HTTP server and port for hardware errors. Source profiles distinguish real OS fallback from LHM readings. Missing optional sensors are normal on some laptops. Keep enough disk space for audit and metadata schema changes; six-hour estimates depend on observed sensor set/cadence and are not guarantees.

Future Linear Regression, MLP, CNN and LSTM integration should use separate thermal task artifacts, chronological/session splits and training-only fitted transformations. These diagnostics and smoke recordings are not controlled performance evidence or hyperparameter-selection data. Record workload and ambient conditions; shared regression tests ran during this smoke test, so observed heating must not be attributed to a controlled thermal protocol.

References: [Paho callback API](https://eclipse.dev/paho/files/paho.mqtt.python/html/client.html), [psutil API](https://psutil.io/).

## Complete thermal machine-learning workflow

The completed six-hour source is `datasets/thermal_monitoring/raw/thermal_20261205T161934_f945ae5f2553.csv`. The central executable notebook is `notebooks/Thermal_Complete_Analysis.ipynb`; its retained outputs include actual acquisition checks, EDA, train/validation selection, four-model training/evaluation, six fault scenarios, reload checks and offline dropout verification. Raw measurements are never overwritten.

From SmartSoft root:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab smart-soft-saas-backend\thermal_monitoring\notebooks\Thermal_Complete_Analysis.ipynb
```

Choose the existing project Python environment and run all cells. Execution creates new collision-safe thermal experiment runs through the shared persistence utility, under `thermal_monitoring/artifacts/`. It does not retrain or overwrite gas/CO2 artifacts. The current selection/configuration is `artifacts/deployment.json`; reports, figures, metrics and verification files are in `reports/pipeline/`.

Production code is outside the notebook:

- `pipeline.py`: strict loading, shared chronological split/features/sequences, training using original team model classes, measured evaluation, shared artifact persistence, fixed fault diagnostics and figures.
- `runtime.py`: identical causal feature generation, model/scaler reload, shared supervision, precautionary replacement policy, offline replay, independent live hardware watchdog.
- `service.py`: thermal-only adapters on the existing web backend, explicit replay/live source labels, opt-in worker controls.

### Launch the app and use thermal inference

From SmartSoft root, start/restart the existing backend so it loads the new thermal endpoints:

```powershell
.\.venv\Scripts\python.exe smart-soft-saas-backend\web_api.py
```

Open `http://127.0.0.1:8765/thermal`. If that port already has an older backend, stop it with Ctrl+C and restart, or use `--port 8766` and open `http://127.0.0.1:8766/thermal`. The existing frontend build is updated. If rebuilding in a restricted Windows workspace, run `npm.cmd run build -- --configLoader runner` from `smart-soft-saas-frontend` (ordinary Vite config bundling may hit denied ancestor-directory access).

The page defaults to **OFFLINE REPLAY**, with original recorded timestamps. Choose a labelled simulated fault to alter a replay copy. Live is opt-in: select **Live hardware**, then **Start live inference**. The source badge and timestamps distinguish both modes; missing values stay unavailable. **Stop live inference** stops the worker; Ctrl+C stops the backend. Live workers have a one-hour safety duration and retain the latest 900 observations in memory. They do not launch a new six-hour CSV acquisition.

Standalone replay or bounded live validation can also run from the project root:

```powershell
.\.venv\Scripts\python.exe -m thermal_monitoring.runtime
```

For the module command above, first set `$env:PYTHONPATH=(Resolve-Path .\smart-soft-saas-backend).Path`. Then use `--rows 220` for offline replay or `--live --seconds 180` for actual hardware inference. Live requires the broker, ESP32 publisher and LibreHardwareMonitor. Around 75 observations (approximately 148 seconds) are needed for the current 120-second feature history plus 15-observation sequence. This is explicit warmup, not fabricated estimates. Required hardware dropout invalidates prediction history until adequate real context returns. MQTT temperature messages are not required to schedule independent hardware sampling or model predictions.

Endpoints on the existing server: `GET /api/thermal/summary`, `GET /api/thermal/replay?limit=600&fault=missing` (optional fault), `GET /api/thermal/live`, and same-origin `POST /api/thermal/control` with `{"action":"start"}` or `{"action":"stop"}`. Client-provided model paths are not accepted; trusted registered artifact hashes are checked on load. Model loading failures are surfaced, never replaced by invented live values.

### Scientific scope and current limitations

Current training uses 70%/15%/15% chronological partitions, with history reset at partitions and timestamp gaps outside the observed 1–3 second tolerance. No global imputer is fitted and no temperature label is filled. Missing hardware rejects affected windows. Windows of 30/60/120/300 seconds are probed on common validation timestamps; all four final models use the same 70 engineered hardware features and the same accepted sequence timestamps. Scalers are fitted only on training observations. The baseline is a training-derived constant.

The CNN was selected from validation, while Linear Regression has the better final test score. The selection remains unchanged to avoid choosing against held-out test results. The residual supervisor has substantial false alarms on the shifted test trajectory and misses the isolated spike under its two-observation persistence rule. These measured failures are retained in the notebook/report; the pipeline is a **research implementation, not a validated unattended industrial safety system**. Do not retune thresholds using these final test scenarios.

SensorSupervisor supplies evidence; thermal routing selects an estimate when the physical target is unavailable or persistent alarms occur, and returns to physical output after three healthy residual observations. Statistical alarms remain candidates rather than confirmed failures. Frozen/slew/residual evidence is not a trained six-class fault classifier. Model-only inference latency is measured separately from feature construction, HTTP latency and window warmup.

The one session includes 50 above-range temperature labels rejected by the existing 50 C acceptance boundary and 15 duplicates; raw evidence remains available. This censors the learned target range. Placement was not recorded and environmental/workload factors were not controlled. Chronological holdout accuracy does not establish generalization to another day, computer, placement or environment. Keep humidity optional. Inspect `reports/pipeline/IMPLEMENTATION_REPORT.md` for measured results, test outcomes, encountered errors and the live validation status.

### Choose a different thermal model

On `/thermal`, use **Data source & operating controls > Model > Linear Regression** (or MLP/CNN/LSTM). Replay switches immediately, and the choice is remembered in that browser. The original validation recommendation remains CNN in the comparison section; a manual runtime choice does not rewrite experiment history or retrain models.

For live monitoring, click **Stop live inference**, wait for STOPPED, choose the model, then click **Start live inference**. The selector is disabled while live inference is running; a new model starts with a fresh history warmup. Stopped results from a different model are not presented as predictions from the newly selected model.

Backend replay accepts `model=linear` in `/api/thermal/replay`; live start accepts `{"action":"start","model":"linear"}`. Each selected family loads its own verified artifacts. Manual alternatives calibrate the residual threshold from that model's saved **validation** residuals using the original quantile/minimum policy, never held-out test values. Physical supervision settings and the saved recommendation are preserved.
