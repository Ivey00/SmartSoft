# Thermal acquisition implementation report

Date: 2026-12-05. Current Git branch: `master`. No branch change, commit or push was performed. The existing root environment is Python 3.13.18.

## Delivered implementation

Renamed `smart-soft-saas-backend/mqtt_dh11/` to `smart-soft-saas-backend/thermal_monitoring/`. Its only original file is preserved byte for byte as `discover_sensors_original.py`; `discover_sensors.py` now performs context-aware discovery and saves an auditable mapping. Repository searches found no imports or configuration references requiring an old-path migration.

New modules: `__init__.py`, `configuration.py`, `config.yaml`, `sensor_mapping.py`, `hardware_client.py`, `mqtt_client.py`, `data_validator.py`, `storage.py`, `dashboard.py`, `data_collector.py`, `README.md`, and acquisition tests. Root `requirements.txt` declares MQTT/HTTP/OS/config dependencies; `requirements-lock.txt` adds the already installed `paho-mqtt==2.2.0` with no dependency version upgrades. The raw thermal directory is ignored in `.gitignore`; `pytest.ini` includes thermal tests in default collection.

Implemented real MQTT subscription using callback API VERSION2 and bounded reconnect backoff; HTTP acquisition with bounded timeout; independently attributed psutil fallback; locked reception history; UTC timing plus monotonic scheduling; explicit freshness/duplicate/invalid/disconnection flags; uptime-reset detection; incremental CSV and full MQTT event journal; unique sessions; progress dashboard; automatic completion and graceful Ctrl+C; metadata, mapping and quality sidecars. No firmware, gas/CO2 model, frontend or existing raw dataset was changed. No preprocessing or model training was performed.

## Verification

- **46 acquisition tests passed**, covering payloads, malformed/nonfinite values, sensor context, optional/ambiguous sensors, stale/retained/duplicate/restart behavior, timing cutoff, HTTP/MQTT outages, CSV/journal persistence, disk-write failure visibility, bounded scheduling, completion, interruption and cleanup.
- **240 existing shared tests passed** in 80.08 seconds. Default pytest collection now discovers **286 tests**.
- Dependency installation check: `python -m pip install --no-index -r requirements.txt` succeeded with all requirements already satisfied. `python -m pip check`: **No broken requirements found**.
- Python compilation and `git diff --check` succeeded. No upgrade was required.
- Dependencies: paho-mqtt 2.2.0, requests 2.34.2, psutil 7.2.2, PyYAML 6.0.4.

## Live discovery

The local HTTP endpoint returned **173 real sensor leaves**. CPU Memory Power was observed but deliberately excluded (known constant zero). GPU load means the discovered D3D 3D engine, not total GPU utilization. Core frequency is the arithmetic mean of ten discovered per-core clocks, excluding bus speed. NVMe composite temperature is an additional independent candidate feature.

| Feature | Available rows | Selected source | Actual discovered IDs |
| --- | --- | --- | --- |
| cpu_usage_pct | 60/60 | LibreHardwareMonitor | /intelcpu/0/load/0 |
| cpu_temperature_c | 60/60 | LibreHardwareMonitor | /intelcpu/0/temperature/1 |
| cpu_package_power_w | 60/60 | LibreHardwareMonitor | /intelcpu/0/power/0 |
| cpu_cores_power_w | 60/60 | LibreHardwareMonitor | /intelcpu/0/power/1 |
| cpu_platform_power_w | 60/60 | LibreHardwareMonitor | /intelcpu/0/power/4 |
| cpu_frequency_mhz | 60/60 | LibreHardwareMonitor | /intelcpu/0/clock/1, /intelcpu/0/clock/2, /intelcpu/0/clock/3, /intelcpu/0/clock/4, /intelcpu/0/clock/5, /intelcpu/0/clock/6, /intelcpu/0/clock/7, /intelcpu/0/clock/8, /intelcpu/0/clock/9, /intelcpu/0/clock/10 |
| cpu_voltage_v | 60/60 | LibreHardwareMonitor | /intelcpu/0/voltage/0 |
| gpu_usage_pct | 60/60 | LibreHardwareMonitor | /gpu-intel-integrated/%5C%5C%3F%5CPCI%23VEN_8086%26DEV_46A8%26SUBSYS_0B041028%26REV_0C%233%2611583659%260%2610%23%7B1ca05180-a699-450a-9a0c-de4fbe3ddd89%7D/load/7 |
| gpu_temperature_c | 0/60 | unavailable | - |
| ram_usage_pct | 60/60 | LibreHardwareMonitor | /ram/load/0 |
| fan_speed_rpm | 0/60 | unavailable | - |
| storage_temperature_c | 60/60 | LibreHardwareMonitor | /nvme/0/temperature/0 |

The complete sensor tree, units, exclusions, values and availability are in [sensor_mapping.json](sensor_mapping.json) and the final session mapping. No guessed IDs or substitute zeros were used.

## Real smoke tests and correction

Three real two-minute sessions were retained without rewriting raw data:

| Session | Rows | Accepted targets | Completion |
| --- | --- | --- | --- |
| thermal_20261205T153242_6692df871033 | 60 | 58 | COMPLETE |
| thermal_20261205T153544_9fad11844d83 | 60 | 0 | COMPLETE |
| thermal_20261205T153736_ff91a9288302 | 60 | 58 | COMPLETE |

The first test established live acquisition. During the second test, RH fell below the configured 20% lower validation bound, exposing an auxiliary-validation coupling: valid temperature labels were being rejected solely for humidity. This was corrected and covered by explicit tests. The final run below verifies the correction. These development recordings are diagnostics, not controlled training experiments; shared tests also ran during part of development, so workload was not experimentally controlled. Keep the earlier session schemas and validation behavior distinct in any later review.

### Final verified session

- CSV: [final real recording](../raw/thermal_20261205T153736_ff91a9288302.csv). Start **2026-12-05T14:37:36.930Z**, end **2026-12-05T14:39:36.933Z**.
- Planned duration **120 s**, actual **120.003 s**, interval **2 s**; **60/60 theoretical rows**.
- **58 valid temperature labels (96.67%)**; **2 startup DISCONNECTED rows**. No stale, duplicate or invalid target rows after startup.
- Accepted temperature range **41.2 to 43.4 C**. Raw auxiliary RH **14.0 to 15.0%** was below the configured rated range. It is preserved and flagged; **all 60 humidity fields are empty**, including startup, while valid temperature targets remain usable for later scientific review.
- **59 MQTT events** persisted in the journal; received event count matches metadata. All invalid auxiliary observations remain auditable between ticks.
- MQTT interruptions **0**; HTTP interruptions **0**; failed HTTP requests **0**.
- Synchronization delta: min **1589.0 ms**, mean **1632.5 ms**, max **1642.0 ms**. This is host reception versus HTTP completion, not true sensor sampling simultaneity.
- Timestamp inconsistencies **0**, skipped ticks **0**, deadline overruns **0**.
- GPU temperature/fan fields were verified empty across all 60 rows. Ten other hardware features were present in every row.
- Four actual diagnostic rows are exported in [smoke_test_example_rows.csv](smoke_test_example_rows.csv); full timing/status statistics are in [implementation_report.json](implementation_report.json) and the session sidecars.
- CSV size **3,469,130 bytes**; extrapolated six-hour CSV approximately **0.62 GB**, plus event journal and sidecars. Reserve at least 1 GB with additional operational headroom.

## Start the approved full experiment

The six-hour experiment **has not been started**. After reviewing the smoke results and giving explicit approval, run from SmartSoft root:

```powershell
Set-Location .\smart-soft-saas-backend\thermal_monitoring
..\..\.venv\Scripts\python.exe data_collector.py --duration-hours 6
```

Stop with **Ctrl+C once** and wait for the final metadata summary. The normal run ends automatically after six hours; 10,800 is the theoretical tick count, not a promised number of accepted labels. See the [module README](../../../smart-soft-saas-backend/thermal_monitoring/README.md) for Mosquitto, LibreHardwareMonitor, configuration and troubleshooting commands.

## Remaining limits and recommendations

No live-service blocker remains. GPU temperature and CPU fan speed are genuinely unavailable. MQTT authentication is not implemented for a protected remote broker; this experiment uses the existing local listener. LHM cache age and the physical DHT11 sample time are unknown. An uptime decrease can represent an ESP32 reboot or 32-bit timer wrap. An abnormal JSON packet over 4096 bytes is explicitly marked truncated in the raw audit fields. Forced termination can leave RUNNING metadata, while already fsynced rows remain on disk.

Check DHT11 placement, calibration, expected humidity range and the exact device datasheet before the long experiment; low humidity is a flagged measurement, not proof of a broken sensor. Preserve this evidence. Keep humidity optional and separate from the hardware predictor set. Do not tune models or choose thresholds from these diagnostics. Later feature engineering/training should use chronological/session splits and training-only fitted transformations. Keep the PC powered and awake; document ambient conditions, workload and sensor placement. Review availability, timing flags and quality counters before training any of the four architectures.
