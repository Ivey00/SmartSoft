# SmartSoft on Render

The cloud application is one Docker Web Service. Waitress serves the React build and Python `/api` routes on the same origin. Render terminates HTTPS. The runtime binds to `0.0.0.0:$PORT` (default `10000`). There is no separate frontend service, MQTT broker, database, hardware agent or acquisition worker.

## Local and cloud behavior

| Capability | Local development | Production Docker |
| --- | --- | --- |
| Dashboard, dataset explorer, model comparisons and metrics | Available | Available |
| Saved Linear Regression, MLP, CNN and LSTM predictions | Available | Available |
| CO, NOx, SO2, O3 and both CO2 configurations | Available | Available |
| Recorded thermal experiment, four models, replay and six fault simulations | Available | Available |
| PC hardware monitoring / connectivity page | Available | No navigation, page or live API |
| ESP32/DHT11 live MQTT acquisition and controls | Available, opt-in | No selector, controls, polling, live API or worker |

Historical hardware measurements remain part of the recorded thermal experiment. They are not cloud telemetry. Physical sensors and the Windows telemetry endpoint are on the local computer/network; the cloud demonstration therefore uses recorded observations. It neither invents live measurements nor connects back to the PC.

`SMARTSOFT_ENV` defaults to `development`. The frontend additionally uses `VITE_SMARTSOFT_MODE`, defaulting to local capabilities; Docker explicitly builds it with `production`. Backend capability checks also hide local controls when a development build connects to a production API. Changing a runtime variable cannot reintroduce controls into a production frontend build.

Production defaults to `SMARTSOFT_LOW_MEMORY=1`. PRSA data is read one station at a time, exact archive metadata is reduced across all station files, and heavy API requests are serialized. Models are loaded only for the current prediction and released afterwards; thermal replay results are not cached. All fitted models and interactive predictions remain available. Model switching and repeated replays can take longer, especially on Free's 0.1 CPU allocation. Development retains its original caches and concurrency. Setting `SMARTSOFT_LOW_MEMORY=0` restores the larger production caching behavior and is unsuitable for the tested 512 MB configuration.

## Run locally in development

From the SmartSoft root in PowerShell:

```powershell
$env:SMARTSOFT_ENV = 'development'
Set-Location smart-soft-saas-frontend
npm.cmd ci
$env:VITE_SMARTSOFT_MODE = 'development'
npm.cmd run build -- --configLoader runner
Set-Location ..
.\.venv\Scripts\python.exe smart-soft-saas-backend\web_api.py --port 8765
```

Open `http://127.0.0.1:8765`; press **Ctrl+C** in that terminal to stop. Existing local acquisition commands/configuration remain unchanged. No acquisition is started automatically.

## Deployment assets and reproducibility

The prepared `deployment/bundle/` contains six archive parts (at most 40 MiB each) and a SHA-256 manifest. It exports 28 existing fitted models, fitted preprocessing artifacts, metrics/predictions, required source datasets and recorded scientific reports. No training occurs. Raw recordings and original weights are preserved.

Only exported copies of joblib metadata are rewritten to portable paths. Linux predictions were compared with the original Windows predictions for all 28 model/task pairs. Text exports remove developer home paths and named credential/host fields; sensor mappings, raw MQTT/HTTP journals, `.env` files and machine-specific hardware settings are excluded. The bundle contains research data/results, so publish it only to the intended repository audience.

To regenerate after an intentional source-artifact update, use the project's original fitted-artifact-compatible environment:

```powershell
.\.venv\Scripts\python.exe deployment\prepare_bundle.py
.\.venv\Scripts\python.exe deployment\build_context.py
docker build --progress=plain -t smartsoft:production deployment\build-context
```

The second command stages an explicit source allowlist and avoids traversing Windows training/test directories with restrictive permissions. It is also useful for auditing the exact context before building. A clean Linux Git checkout on Render can build directly with `docker build -t smartsoft:production .`.

The runtime uses pinned Linux production dependencies and CPU-only PyTorch. It excludes Jupyter, plotting/training tools, pytest, `paho-mqtt`, `psutil`, hardware transports and the Node toolchain. Node is used only in the frontend build stage. The final process runs as UID 10001 and does not require a writable dataset or persistent disk.

The existing seven bundle files are now tracked in the repository; the staging folders and machine-specific validation output remain ignored. **A clone without the bundle cannot build.** If intentionally regenerating the bundle later, new part names must be explicitly included (`git add -f deployment/bundle`) and obsolete tracked parts reviewed. For this memory optimization the bundle is unchanged: publish only the reviewed source/configuration updates. Review `git status` and the staged diff before making your own commit and push. Do not add `deployment/staging`, `deployment/build-context`, raw audit journals, `.env`, `.venv` or local credentials. No commit/push has been performed by this optimization.

## Test the production image yourself

```powershell
docker run --detach --name smartsoft-cloud --memory=512m --memory-swap=512m --cpus=0.1 -p 10000:10000 -e SMARTSOFT_PUBLIC_URL=http://localhost:10000 smartsoft:production
Invoke-RestMethod http://localhost:10000/api/health
docker logs smartsoft-cloud
docker stats --no-stream smartsoft-cloud
```

Open `http://localhost:10000`. Use that hostname consistently because prediction POST requests validate the origin. Stop with `docker stop smartsoft-cloud`; remove the stopped test container with `docker rm smartsoft-cloud`. The image and original local recordings remain available.

Optional repeatable checks:

```powershell
.\.venv\Scripts\python.exe deployment\benchmark_container.py --memory 512m --cpus 0.1 --port 18081 --name smartsoft-my-benchmark --output deployment\reports\my-benchmark.json
docker exec smartsoft-cloud python -m pip check
docker exec smartsoft-cloud python deployment/validate_models.py --compare deployment/golden-model-parity.json
Set-Location smart-soft-saas-frontend
$env:SMARTSOFT_BASE_URL = 'http://localhost:10000'
$env:SMARTSOFT_TEST_MODE = 'production'
npx.cmd playwright test tests/production.spec.ts
```

Create `deployment/reports` first if using a fresh checkout. The benchmark leaves its named container available for inspection; stop/remove it when finished. Reusing a container name requires removing that previous test container first.

To repeat the final Free-quota health/concurrency check from the project root: `.\.venv\Scripts\python.exe deployment\check_free_health.py --output deployment\reports\my-health-check.json`. It leaves `smartsoft-free-health` running for inspection. The low CPU quota means this test takes several minutes; the measured full 79-request workload took about ten minutes. Cold requests can take 30–40 seconds, and queued heavy requests can take longer.

## Exact Render setup (only after approval)

1. Review the latest low-memory results in the [validation report](PRODUCTION_REPORT.md) and bundle publication. Upload the reviewed changes and all bundle parts to your chosen repository yourself. The audited local branch is `master`; select the actual branch you publish, without renaming branches for this deployment.
2. In the existing **SmartSoft** Render project, choose **Create new service → Web Service**. Connect that repository and branch.
3. Choose **Docker**. If the repository root is SmartSoft, leave **Root Directory** blank, **Dockerfile Path** `./Dockerfile`, **Docker Build Context Directory** `.`. If SmartSoft is nested in the repository, set Root Directory to that relative SmartSoft folder; the Dockerfile/context are then relative to it. Keep the Docker command override blank so the image CMD is used.
4. Select **Free (512 MB)**. The optimized version is designed for this limit; the original unoptimized version failed it. No paid upgrade is required by the prepared configuration. Choose a nearby region (for example Frankfurt).
5. Set `SMARTSOFT_ENV=production`, `SMARTSOFT_LOW_MEMORY=1`, `PORT=10000`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`. Do **not** upload local hardware/MQTT configuration or secrets. Do not copy the example public URL literally. Render supplies `RENDER_EXTERNAL_URL`; only set `SMARTSOFT_PUBLIC_URL` when adding your actual custom domain (scheme + host, no path).
6. Set **Health Check Path** `/api/health`. Set **Auto-Deploy** to **Off**. No disk, background worker, MQTT service or extra build/start command is required.
7. When ready to publish the app, click **Deploy Web Service**. Watch build logs for `Verified 1059 exported files; 28 models`, frontend build success and the Waitress startup message. Wait for healthy status.
8. Open the public HTTPS URL. Check `/api/health`, `/api/catalog` (`environment=production`, `local_hardware=false`, 24 gas/CO2 runs), dashboard, all model families, dataset charts, comparisons and thermal replay/fault simulations. Confirm no connectivity navigation or live source option. `/api/thermal/live`, `/api/thermal/control` and `/connectivity` should return 404.
9. Check Render's runtime memory/CPU charts and logs with representative visitors. Local startup/latency figures are not a Render performance guarantee. Future releases remain manual through **Manual Deploy** after you approve them.

For the existing `smartsoft-uv8u` service, create no second service: publish the reviewed code changes, keep the existing Free plan, update the environment variables above and use **Manual Deploy → Deploy latest commit**. Keep Auto-Deploy off. The model/data bundle is unchanged; do not regenerate it or retrain models for this optimization. Changing `render.yaml` alone does not alter a service created manually through the dashboard.

Alternatively use **New → Blueprint** with the reviewed `render.yaml` (`plan: free`). Blueprint creation itself can create/deploy a service, so it is also an approval step. `autoDeployTrigger: 'off'` disables later automatic deploys, not the initial service creation. Free services sleep after 15 idle minutes; the next visit can require a wake-up wait. Monitor actual Render memory/CPU after the approved release; local quota tests are not a high-concurrency guarantee.

Official references: [Docker](https://render.com/docs/docker), [Web services / PORT](https://render.com/docs/web-services), [Compute plans](https://render.com/docs/compute-plans), [Blueprint fields](https://render.com/docs/blueprint-spec), [Free limitations](https://render.com/docs/free).
