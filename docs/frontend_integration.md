# Frontend integration audit

The audit on 3 December 2026 found a Python utility backend, no HTTP service, and an empty frontend directory. The current checkout is `LSTM-By-Firdaous`; it is preserved. Four model families exist: Linear Regression, CNN, LSTM and MLP. Eight real LSTM manifests exist locally: four smoke runs and four full benchmark runs. Only the four full runs have evaluation exports. Other model families have no saved runs. No ESP32, broker or MQTT implementation exists.

| Verified capability | Interface and integration |
| --- | --- |
| Strict shared CSV loaders, four pollutant definitions | Command Center, Monitoring and Explorer; local read-only HTTP adapter, bounded chart series and paginated rows |
| Cleaning, bounded filling, flag-only anomaly detection | Intelligence; existing review reports, distinct feature flags and row unions, raw missing markers normalized only in display copies |
| Feature engineering, chronological splits, fitted scaling | System and Prediction Lab; saved manifests/schema, existing inference pipeline, no refitting |
| Real LSTM checkpoints, raw-history inference | Prediction Lab; explicit POST, one station, historical endpoint, saved training-fitted objects on CPU |
| Experiment discovery, metrics, predictions, histories | Comparison and System; validated local manifests/artifact hashes, no synthetic runs in real metrics |
| Six fault experiments: spike, offset, drift, frozen, missing, disconnection | Intelligence; registered simulation artifacts explicitly labeled, independent of physical device status |
| Incremental supervisor/CUSUM and trusted fallback | Intelligence explanations and saved experiment artifacts; no invented physical alarms or uncalibrated production thresholds |
| Offline scientific reports, plots and animations | System artifact downloads; only registered safe artifacts, HTML downloads, no arbitrary file paths |
| Future hardware | Connectivity; typed contracts and honest pending states, no fake messages/devices |

The transport is deliberately small: Python's standard-library threaded HTTP server, loopback binding, same-origin checks on POST, GET-only source/artifact access, bounded input/body/query sizes and no upload/deserialization of user-supplied files. It does not alter shared utilities. Production hosting/authentication, live ingestion and remote multiuser access are outside this local research frontend. No Site is published and no source is committed or pushed.

The React/TypeScript/Vite client uses TanStack Query for server state and modular Apache ECharts for scientific charts. CSS design tokens implement the industrial palette without a component framework dependency. Missing hourly rows are reindexed to null for display; charts never interpolate gaps. Aggregated histograms/correlations and pagination are computed by the adapter, not on massive browser tables. Full-dataset quality diagnostics are descriptive, not tuning recommendations. Historical filters use dataset-local naive timestamps, not browser time zone conversion.
