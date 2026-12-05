# CO₂ Bolzano dataset audit

Status: SUITABLE_WITH_DOCUMENTED_LIMITATIONS. Completed before any CO₂ model fitting.

All four official file MD5 values verified. 311,692 total raw rows; selected 2024: 100,325 rows (4,314,063 bytes). Hourly modelling copy: 8,784 rows (810,879 bytes).

Features A: Temperature (°C), Humidity (%), Noise (dB), Pressure (hPa). Features B: Temperature and Humidity only. Target: measured CO2 (ppm). No target history, occupancy label, Light, HumidityRatio or unrelated emissions-factor data is used.

The local 2024 MD5 matches Zenodo. The publisher identifies HomeCoach measurements; the manufacturer documents CO₂ measurement and calibration. Exact sensor internals and traceable calibration for this unit remain unverified.

Clock-transition rows excluded: 22. Conflicting repeated autumn timestamps cannot be ordered into verified DST folds. They are not averaged as though they were duplicates. Hourly bins use at least 9 observations per channel, end labels, and no interpolation/filling.

Raw target range: 333–4270 ppm; below 400 ppm: 1,154; 3-sigma descriptive candidates: 1,116. Peaks remain in raw data. No confirmed faults are inferred from these flags.

Full per-file schema, intervals, missingness, duplicate counts, statistics, correlations, processing policy and hashes are in dataset_audit.json. Figures are in figures/.

- No independent reference analyzer, occupancy, ventilation/window truth or maintenance record.
- Below-400 ppm values are retained as calibration candidates, not automatically rejected sensor faults.
- Hourly averaging smooths short spikes; estimators target hourly concentration, not instantaneous 5-minute peaks.
- One room/year cannot establish transfer to other rooms, sensor brands or DHT11 precision.
- Timezone is unspecified; ambiguous clock-change rows are excluded and resulting gaps are not filled.

## Attribution and primary sources

Pozza, C. (2026). Indoor Environmental Quality – Residential Apartment, Bolzano, Italy (2023–2026). Zenodo. DOI 10.5281/zenodo.20098783. MODERATE GA 101069834.

- [dataset](https://zenodo.org/records/20098783)
- [measurement](https://helpcenter.netatmo.com/hc/en-us/articles/360025147571-How-does-the-air-quality-measurement-work)
- [calibration](https://helpcenter.netatmo.com/hc/en-us/articles/360025217051-How-do-I-calibrate-my-Smart-Indoor-Air-Quality-Monitor)

CC BY 4.0 permits use/adaptation with attribution. This processed copy is an hourly aggregation with coverage gating and ambiguous-clock exclusions. It is not the unmodified source.
