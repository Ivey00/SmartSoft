# Production preparation and validation

## Latest update: 512 MB production optimization

Updated on **6 December 2026** to support the existing Render budget. The original failure below applies to the original implementation, not this optimized image. `render.yaml` now selects `plan: free`; the paid 2 GB recommendation in the historical sections below is superseded. The optimized image has been tested locally and has not been pushed or redeployed automatically.

All 28 trained model/task pairs, interactive predictions, all source datasets, scientific metrics/comparisons, recorded thermal experiments, replay and fault simulation remain available. No feature was replaced with precomputed predictions. No weights, scalers, scientific thresholds, raw data or original experimental reports were changed; no retraining occurred. Live hardware remains local-only.

### Changes

- `app_environment.py`: production-only `SMARTSOFT_LOW_MEMORY=1` default, garbage collection and optional Linux allocator trimming after requests. Development behavior remains unchanged.
- `utils/data_loader.py`: optional station-specific PRSA reads reuse the original strict parser and validation, without loading or retaining the twelve-station archive. Full-dataset loading remains the default for the shared research utilities.
- `web_api.py`: station-specific explore/export/inference; exact archive catalog summaries calculated one station at a time and cached as small metadata; no resident model cache in low-memory mode. All 12 stations still contribute to catalog counts/ranges/missing rates; no rows are sampled away or converted to lower precision.
- `production_server.py`: serialize heavy API requests to bound overlapping model/data allocations; static requests and health probes bypass this application lock. Low-memory mode uses eight lightweight HTTP threads so queued data requests do not immediately occupy every thread available for health probes. Development/other transport modes retain two. This is intended for a small demonstration workload.
- `thermal_monitoring/service.py`: do not retain replay result caches in low-memory production. Local replay caching and acquisition remain unchanged.
- `Dockerfile`, production example and `render.yaml`: explicit low-memory mode, numeric worker environment limits of one, `MALLOC_ARENA_MAX=2`, Free plan, automatic deployment still off.
- `deployment/benchmark_container.py`: configurable CPU quota, no-swap memory limit, comparison/evaluation coverage for every gas/CO2 task and maximum 1,200-row thermal replays.
- `deployment/check_free_health.py`: cold catalog/inference, four queued heavy requests and external health probes with a five-second deadline at Free CPU/RAM quotas.
- `tests/test_low_memory.py`: exact station-read equivalence, complete catalog statistics, model lifecycle, local-mode preservation and serialized request/independent health behavior. README/deployment instructions now explain the existing Free-service update.
- The final Docker health check uses exec form (no orphaned shell children), a 20-second process timeout and 60-second interval. External Render health checks still use the existing `/api/health` route.

### Results

| Validation | Actual result |
| --- | --- |
| Shared backend, acquisition, pipeline and production tests | **326 passed**, 172.58 seconds; zero failures/errors; `reports/low-memory-development-tests.xml` |
| Network-isolated standalone model parity at 512 MiB/no swap | **28/28 passed**, 47.444 seconds, exit 0, no OOM; `reports/low-memory-parity.json` |
| Initial HTTP workload, 512 MiB/no swap, 1 CPU | **45 requests passed**; all 28 numerical outputs match references; peak **343,719,936 bytes (327.80 MiB)** |
| Expanded HTTP workload, 512 MiB/no swap, 1 CPU | **79 requests passed**; all 24 evaluation views, all six task comparisons, four maximum-length thermal replays, six faults, concurrent PRSA requests and excluded route checks; `reports/low-memory-extended.json` |
| Expanded workload startup / elapsed | **1.774 seconds / 50.820 seconds** |
| Expanded workload idle / loaded Docker working set | **60.46 MiB / 249.1 MiB** |
| Expanded workload cgroup peak | **332,640,256 bytes (317.23 MiB)** |
| Expanded workload final cgroup current memory | **265,117,696 bytes (252.84 MiB)** |
| Production browser, final image | **1 passed**, 22.4 seconds; historical inference, model selection, plots and replay work; live pages/controls/requests absent |
| Production dependencies | `pip check`: **No broken requirements found** |
| Physical transport isolation at 512 MiB/no swap | Passed with networking disabled and socket calls trapped: zero outgoing attempts; no hardware transport modules, live worker or extra Python threads |
| Original artifact/dataset preservation | All **1,059** exported source hashes still match; bundle unchanged: `b99d85c422630d5bd3730910f37134659b846a1c4510d236ccca938516e619a8` |
| Complete application workload at Free CPU quota | **79 requests passed**, 512 MiB/no swap/**0.1 CPU**; startup **21.418 seconds**, elapsed **620.446 seconds**; `reports/low-memory-free-cpu.json` |
| Free CPU quota cgroup peak / loaded working set | **352,632,832 bytes (336.30 MiB) / 252.8 MiB** |
| Final-image functional rerun after probe/thread correction | **79 passed**, 512 MiB/no swap/1 CPU; startup **2.428 seconds**, elapsed **93.107 seconds**, peak **343,556,096 bytes (327.64 MiB)**, loaded working set **254.7 MiB**, Docker healthy; `reports/low-memory-final.json` |
| Final-image health/concurrency validation at Free CPU quota | **Passed**, 512 MiB/no swap/0.1 CPU; cold catalog and CNN inference, two queued SO2 comparisons, a 1,200-row CNN thermal replay and station exploration; **178 successful external health probes**, worst response **1.928 seconds**, Docker healthy with **zero failing probes**; `reports/low-memory-health.json` |
| Final health/concurrency test memory / elapsed | Peak **324,349,952 bytes (309.32 MiB)**; **242.856 seconds** total; no OOM |
| Focused policy/API tests after final transport change | **14 passed**, 18.80 seconds |
| Final image | `sha256:eb0a50a2c7fec167d038525c10b0f618bc08a9ab4829396bd4859cc5345bd93d`; **2,626,526,205 bytes** reported by Docker |

The full Free-CPU workload exposed repeated timeouts in the original shell-form Docker health probe, despite passing all 79 application checks. The final correction uses an exec-form probe with more startup allowance and spare HTTP threads for health traffic. All 79 functional checks and the targeted 0.1-CPU external health test passed on that final image; the earlier Free-CPU workload remains available with its original health-failure evidence rather than being overwritten. The model/data operations are unchanged between these two image revisions.

The original concurrent-workload peak was 676.42 MiB; the optimized expanded workload peaked at 317.23 MiB. Startup and memory measurements depend on allocator state and workload; the larger initial optimized peak of 327.80 MiB is also retained above rather than reporting only the lowest run.

Models are restored on demand, so repeated predictions and model switching can cost more CPU. Heavy requests queue rather than allocating several datasets/models together. At 0.1 CPU, the initial catalog took 28.9 seconds and the slowest standalone request took 39.9 seconds in the full workload. In the final four-request queued test, individual requests waited up to 78.8 seconds while health remained responsive. These measurements support a small research demonstration; they are not a guarantee of unlimited concurrency. Actual Render runtime monitoring is still required after the approved release. Free also has shared usage limits and an idle sleep/wake-up delay.

### Update the existing Render service

Keep `smartsoft-uv8u` on its existing Free instance. After reviewing and publishing these source changes, set `SMARTSOFT_ENV=production`, `SMARTSOFT_LOW_MEMORY=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`, and keep `PORT=10000`. Use **Manual Deploy → Deploy latest commit** and check the memory graphs and all model families. The already tracked model/data bundle needs no regeneration or retraining. `render.yaml` alone does not change manually configured dashboard settings. Nothing has been committed, pushed or redeployed by this optimization.

## Original preparation (historical baseline)

The remainder records the earlier **6 December 2026** preparation and its original 512 MiB failure. Its 2 GB recommendation is retained as evidence of that version and is superseded by the low-memory results above. The existing Git branch was preserved as `master`.

## Architecture and scope

```text
Browser -- HTTPS --> Render TLS proxy
                      |
                      v
              one Docker Web Service
              Waitress / Python 3.13
              0.0.0.0 : $PORT
                  |         |
             React dist     /api
                            |
              immutable trusted model/data bundle
```

The production application retains the dashboard, all four model families, 24 gas/CO2 model/task pairs, four thermal models, predictions, saved metrics/comparisons, dataset charts, diagnostic figures, historical replay and fault simulation. This includes both full-feature and ESP32-compatible **recorded** CO2 profiles, plus the complete recorded thermal experiment. Naming a recorded profile ESP32-compatible does not connect a device.

Real-time PC telemetry and live ESP32/DHT11 acquisition are excluded: the connectivity navigation/route, live source selector, start/stop controls, connection indicators and live polling are absent. Live API endpoints return 404 before importing transport modules. Guards also prevent direct Python initialization of hardware clients, collectors and the live loop in production. MQTT/HTTP hardware clients and the collector are absent from the image, as are `paho-mqtt` and `psutil`. The default development mode retains the existing local implementation, UI and opt-in acquisition behavior.

Recorded CPU/RAM/GPU measurements remain visible as experimental model inputs; they are clearly labelled recorded. This preserves the research results without suggesting that the cloud reads the visitor's or developer's hardware. Statistical alarms remain candidate evidence, not confirmed physical sensor failures.

## Files created and modified

| Files | Purpose |
| --- | --- |
| `Dockerfile`, `.dockerignore` | Multi-stage React build; Python CPU inference runtime; explicit source allowlist; non-root process; health check; no local configuration or transport modules |
| `render.yaml`, `deployment/.env.production.example` | Production environment, PORT/thread settings, health path, manual deploys and reviewed paid 2 GB plan |
| `requirements-production.txt`, `requirements-production-lock.txt` | Minimal pinned inference/web dependencies and the resolved Linux dependency snapshot |
| `smart-soft-saas-backend/app_environment.py` | Explicit mode/capabilities, local-hardware guard and portable artifact-path resolution |
| `smart-soft-saas-backend/production_server.py` | Waitress WSGI transport for the existing API/static frontend, with bounded JSON request bodies |
| `smart-soft-saas-backend/web_api.py` | Production route exclusion, capability metadata, HTTPS origin allowlist, immutable inventory cache and portable asset/static paths |
| `smart-soft-saas-backend/model_bridge.py` | Separate inference code paths from relocatable result artifacts |
| `smart-soft-saas-backend/utils/{config,persistence}.py` | Optional `SMARTSOFT_DATA_ROOT`; portable dataset and result locations |
| `smart-soft-saas-backend/smart-sensors-models/LSTM/config.py` | Keep Matplotlib setup in development, omit plotting imports from production inference |
| `smart-soft-saas-backend/thermal_monitoring/{pipeline,runtime,service}.py` | Portable bundles and validation references; lazy guarded live worker; recorded replay preserved |
| `smart-soft-saas-backend/thermal_monitoring/{hardware_client,mqtt_client,data_collector}.py` | Reject production initialization before any acquisition starts; preserve local behavior |
| `smart-soft-saas-frontend/src/environment.ts`, `contracts.ts` | Build-time production mode and server capability contract |
| `smart-soft-saas-frontend/src/{App,ThermalMonitoring,pages}.tsx` | Conditional navigation/routes, live controls and indicators; recorded thermal display retained without a UI redesign |
| `deployment/prepare_bundle.py`, `unpack_bundle.py` | Export only trusted existing artifacts/data/results; portable metadata; multipart SHA-256 validation and safe extraction |
| `deployment/build_context.py` | Stage exact build inputs without traversing protected local training/test directories |
| `deployment/validate_models.py`, `golden-model-parity.json` | Compare all 28 actual Linux predictions with the original Windows predictions, without fitting |
| `deployment/benchmark_container.py`, `check_runtime.py` | Reproducible HTTP/resource benchmark and network-isolated runtime check |
| `tests/test_production.py`, frontend `tests/production.spec.ts` | Production API/client isolation and retained recorded features |
| frontend `tests/{co2,frontend}.spec.ts` | Wait for the actual inference response and match a stable text phrase rather than a punctuation encoding variant |
| `.gitignore`, `README.md`, `deployment/README.md`, this report | Keep generated/private material separate; document modes, evidence and exact manual Render steps |

Generated local evidence is in `deployment/reports/`; reviewed deployment payloads are in `deployment/bundle/`. These directories are deliberately Git-ignored pending publication review. Original raw recordings, fitted source artifacts, the professor's project, firmware and Git history were not modified. No retraining took place.

## Deployment payload

| Item | Actual value |
| --- | --- |
| Registered fitted model/task pairs | 28: 24 gas/CO2 + 4 thermal |
| Exported files verified by SHA-256 | 1,059 |
| Exported source files rechecked after preparation | 1,059; **zero changed** |
| Exported files, uncompressed | 534,367,522 bytes |
| Compressed archive | 213,614,562 bytes, approximately 203.72 MiB |
| Bundle parts | Six; each at most 40 MiB, plus one manifest |
| Archive SHA-256 | `b99d85c422630d5bd3730910f37134659b846a1c4510d236ccca938516e619a8` |
| Recorded thermal observations | 10,796; 10,731 valid temperature labels and 65 missing labels |

The bundle includes the UCI dataset, all 12 PRSA station CSVs, the already prepared Bolzano 2024 hourly dataset, the complete six-hour thermal CSV and necessary recorded provenance, fitted scalers/preparation/schema artifacts, registered model weights and evaluation/report files. Smoke-only model runs and unnecessary verbose transport journals are excluded. The original numerical datasets are copied without modification.

Only exported copies of joblib objects and text metadata are made portable; fitted parameters are not recalculated. Exported artifact manifests are updated to describe the actual exported hashes. Source and export hashes remain separately recorded in `bundle-inventory.json`, which is verified during the Docker build.

Docker uses a BuildKit read-only bind mount to unpack the archive during the build, so the compressed archive is not retained as an additional runtime layer. A recursive ownership change was removed to avoid duplicating the dataset layer; root-owned assets remain readable by the non-root service account.

## Verification results

| Check | Result and evidence |
| --- | --- |
| Shared backend + acquisition/pipeline + new production Python tests | **320 passed**, zero failures/errors/skips, 253.693 seconds; `reports/development-tests.xml` |
| Development frontend TypeScript/Vite build | Passed, explicit development capability mode, separate `dist-development` output |
| Production frontend TypeScript/Vite build | Passed inside Docker; explicit production mode |
| Development browser regressions | All seven selected scenarios passed across the initial run and focused rerun: dashboard/navigation/mobile, station/data quality filters, inference, model comparison, CO2 profiles, thermal replay/live controls, thermal model selection |
| Production browser regression | **1 passed** in 21.2 seconds: no connectivity link or live selector/controls; four thermal choices, replay/faults, historical screens and inference; no live API/hardware requests or JavaScript page errors |
| Final-image Linux/Windows model parity | **28/28 passed**, 35.133 seconds; `reports/container-parity.json`; `rtol=1e-5`, `atol=1e-4` |
| Public API workload, 2 GB / no swap | **45 successful requests**, including 24 actual predictions, all thermal model families, six faults, all datasets, comparison/quality and two concurrent PRSA requests; excluded routes independently verified as 404 |
| Network-isolated recorded endpoints | Passed with `--network none` and outgoing `socket.connect` trapped; **zero outgoing attempts**, no transport modules loaded, no live thread; only `MainThread` in the standalone check |
| Physical packages/source files | `paho`, `psutil`, Matplotlib, pytest and notebook packages absent; MQTT client, hardware client and collector files absent |
| Production dependency consistency | `python -m pip check`: **No broken requirements found** |
| Source preservation | All 1,059 exported source files still match their recorded original hashes; `reports/source-and-security-review.json` |
| Git whitespace check | Passed; Windows line-ending conversion notices only |

The development checks exercise the original software contracts and browser controls, including the existing mocked acquisition/watchdog tests. They do not claim a new physical ESP32/MQTT/HTTP acquisition smoke test or require the physical devices to be connected. No new acquisition experiment was started.

Two browser assertions initially failed: the CO2 test checked a result before cold inference finished, and another asserted punctuation with a different encoding. They were corrected without changing prediction behavior; both focused reruns passed. The first container also revealed missing shared benchmark configuration and an unconditional LSTM plotting import. Both were fixed and the final image was rebuilt and independently validated.

The local source-tree Docker context encountered an access-denied error on an unrelated Windows `LSTM/test-runtime` folder. No permissions or contents of that folder were changed. The final image was built successfully using `build_context.py`'s explicit clean staging directory. A Render Git checkout does not contain that ignored local test folder.

## Measured resource use and plan choice

Local measurements use Docker Desktop's **Linux amd64** engine, two CPU quota units, one Waitress process/two request threads, CPU-only PyTorch 2.15.0+cpu and Python 3.13.18. They measure runtime after building; image download/build and Render provisioning/wake-up time are excluded.

| Measurement | Result |
| --- | --- |
| Final image size reported by `docker image inspect .Size` | **2,626,531,913 bytes** (2.63 GB / 2.45 GiB); uncompressed local image accounting, not registry transfer size |
| Original first-build image size | 3,374,763,172 bytes; final is about 748 MB smaller |
| Final 2 GB/no-swap startup to `/api/health` | **1.493 seconds** |
| Idle `docker stats` working memory | **60.75 MiB** |
| Loaded working memory after full workload | **417.8 MiB** |
| Cgroup current memory after workload | **442,589,184 bytes** (422.09 MiB), including cgroup-accounted memory |
| Cgroup peak, including concurrent data requests | **709,279,744 bytes** (676.42 MiB) |
| Full measured workload time | **33.600 seconds** |
| 512 MiB/no-swap trial | **Failed: OOMKilled=true, exit 137**, connection terminated during inference |

Docker working-set memory and cgroup-accounted memory are different measures; the peak is the useful capacity signal. The first 512 MiB trial with Docker's default swap allowance could complete serialized requests, but that is not a reliable Free-plan result. The final strict test uses both `--memory=512m` and `--memory-swap=512m`, disabling swap; it was killed after approximately 20.3 seconds. Do not infer viability from the small idle footprint.

**Recommendation: use the 1 CPU / 2 GB plan (`1c-2g`) for this complete demonstration.** Render's [current plan definitions](https://render.com/docs/compute-plans) identify that configuration; the [Blueprint reference](https://render.com/docs/blueprint-spec) identifies Free as 512 MB. The selected paid plan needs a price review before creation. Local tests used two CPU quota units; timings on Render's one CPU will differ. This is a small demonstration workload, not a high-concurrency capacity certification.

Render Free also [sleeps after 15 minutes without inbound traffic and loses runtime filesystem changes on restart](https://render.com/docs/free). Immutable bundled assets do not need persistent storage, but the observed memory failure already rules out Free for the required full feature set.

## Security and remaining deployment steps

Build inputs exclude `.env`, credentials, Git metadata, the Windows virtual environment, raw transport logs, hardware sensor mappings/configurations and development caches. Exported text and metadata redact named credential/host keys and developer home paths. The source/asset text review found no private keys, credential assignments or remaining developer home paths. Token-pattern hits in three notebook/HTML exports were checked and were false positives inside base64 plot images. This is a targeted packaging review, not a claim of a comprehensive security penetration test.

Frontend requests use relative `/api` URLs, so public HTTPS does not call localhost or require cross-origin CORS. Prediction POST origins are restricted to the configured public/custom domain and Render's provided external URL. Registered checkpoint/joblib artifacts cannot be downloaded through the public artifact API. Public access intentionally exposes the scientific datasets/results made available by the demonstration; review that audience before publication. The app is a public research demo without accounts or tenant isolation.

Remaining deployment prerequisites:

1. Approve publication of the prepared assets and the paid 2 GB service. No paid service has been purchased or created.
2. Include the reviewed source changes and all seven bundle files in the intended repository. The bundle is currently ignored and has **not** been pushed. A repository-only deployment without these files will fail at unpacking.
3. Follow the [exact Render instructions](README.md#exact-render-setup-only-after-approval), select the correct repository root/branch, verify the price, set production environment/health check and keep automatic deployments off.
4. Validate the public URL and actual Render memory/CPU usage after the first approved deployment. Render account permissions, remote build quotas, repository publication and live HTTPS behavior have not been exercised locally.

No unresolved local code/build/test blocker remains for the selected 2 GB demonstration configuration. The deliberate 512 MiB test failure and the pending publication/deployment approval remain explicit. Temporary validation containers are stopped after recording evidence; the local production image is retained for repeatable testing.
