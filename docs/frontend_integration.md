# Frontend integration audit

The initial audit on 3 December 2026 found a Python utility backend, no HTTP service, and an empty frontend directory on `LSTM-By-Firdaous`. During implementation the user merged the team work and switched the checkout to `master`. The frontend now integrates all four implementations: `LinearSensor`, `CNNInference`, `LSTMPredictor` and `MLPInference`. Eight real LSTM manifests exist locally: four smoke runs and four full benchmark runs. CNN, Linear Regression and MLP code and team documentation are present, but their original ignored result folders are not installed in this checkout. No ESP32, broker or MQTT implementation exists. No branch switch, commit or push was performed by the agent.

| Verified capability | Interface and integration |
| --- | --- |
| Strict shared CSV loaders, four pollutant definitions | Command Center, Monitoring and Explorer; local read-only HTTP adapter, bounded chart series and paginated rows |
| Cleaning, bounded filling, flag-only anomaly detection | Intelligence; existing review reports, distinct feature flags and row unions, raw missing markers normalized only in display copies |
| Feature engineering, chronological splits, fitted scaling | System and Prediction Lab; saved manifests/schema, existing inference pipeline, no refitting |
| All four native inference contracts | Prediction Lab; explicit POST, one station, historical endpoint, saved training-fitted objects on CPU; module import isolation and request-state reset; model-specific output normalization |
| Experiment discovery, metrics, predictions, histories | Comparison and System; validated local manifests/artifact hashes, no synthetic runs in real metrics |
| Six fault experiments: spike, offset, drift, frozen, missing, disconnection | Intelligence; registered simulation artifacts explicitly labeled, independent of physical device status |
| Incremental supervisor/CUSUM and trusted fallback | Intelligence explanations and saved experiment artifacts; no invented physical alarms or uncalibrated production thresholds |
| Offline scientific reports, plots and animations | System artifact downloads; only registered safe artifacts, HTML downloads, no arbitrary file paths |
| Future hardware | Connectivity; typed contracts and honest pending states, no fake messages/devices |

The global model-family selector includes every implementation even when its weights are absent. Missing local artifacts are distinguished from missing code. Artifacts are discovered automatically after copying the authors' original result folders; no training is triggered. Default run selection prefers a saved evaluation for the selected split without selecting the best test score. Multi-model overlays require matching benchmark configurations and sample/target hashes, then verify exact row identities and targets. MLP diagnostic estimates are read from `estimated_value`, never from its supervised `output_value`; fallback is always disabled. Linear Regression's absent epoch history is explained rather than fabricated. Supervision figure discovery supports the different artifact keys registered by each team.

The transport is deliberately small: Python's standard-library threaded HTTP server, loopback binding, same-origin checks on POST, GET-only source/artifact access, bounded input/body/query sizes and no upload/deserialization of user-supplied files. It does not alter shared utilities. Production hosting/authentication, live ingestion and remote multiuser access are outside this local research frontend. No Site is published and no source is committed or pushed.

The React/TypeScript/Vite client uses TanStack Query for server state and modular Apache ECharts for scientific charts. CSS design tokens implement the industrial palette without a component framework dependency. Missing hourly rows are reindexed to null for display; charts never interpolate gaps. Aggregated histograms/correlations and pagination are computed by the adapter, not on massive browser tables. Full-dataset quality diagnostics are descriptive, not tuning recommendations. Historical filters use dataset-local naive timestamps, not browser time zone conversion.
