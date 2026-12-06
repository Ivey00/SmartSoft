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

The bundle, staging folders and machine-specific validation output are ignored by Git. **A clone without the bundle cannot build.** After reviewing and approving publication, explicitly include the seven bundle files in your chosen private deployment repository (`git add -f deployment/bundle`), together with the source/configuration changes. Review `git status` and the staged diff before making your own commit and push. Do not add `deployment/staging`, `deployment/build-context`, raw audit journals, `.env`, `.venv` or local credentials. No commit/push has been performed by this preparation.

## Test the production image yourself

```powershell
docker run --detach --name smartsoft-cloud --memory=2g --memory-swap=2g -p 10000:10000 -e SMARTSOFT_PUBLIC_URL=http://localhost:10000 smartsoft:production
Invoke-RestMethod http://localhost:10000/api/health
docker logs smartsoft-cloud
docker stats --no-stream smartsoft-cloud
```

Open `http://localhost:10000`. Use that hostname consistently because prediction POST requests validate the origin. Stop with `docker stop smartsoft-cloud`; remove the stopped test container with `docker rm smartsoft-cloud`. The image and original local recordings remain available.

Optional repeatable checks:

```powershell
.\.venv\Scripts\python.exe deployment\benchmark_container.py --memory 2g --port 18081 --name smartsoft-my-benchmark --output deployment\reports\my-benchmark.json
docker exec smartsoft-cloud python -m pip check
docker exec smartsoft-cloud python deployment/validate_models.py --compare deployment/golden-model-parity.json
Set-Location smart-soft-saas-frontend
$env:SMARTSOFT_BASE_URL = 'http://localhost:10000'
$env:SMARTSOFT_TEST_MODE = 'production'
npx.cmd playwright test tests/production.spec.ts
```

Create `deployment/reports` first if using a fresh checkout. The benchmark leaves its named container available for inspection; stop/remove it when finished. Reusing a container name requires removing that previous test container first.

## Exact Render setup (only after approval)

1. Review the [validation report](PRODUCTION_REPORT.md), the selected paid plan and bundle publication. Upload the reviewed changes and all bundle parts to your chosen repository yourself. The audited local branch is `master`; select the actual branch you publish, without renaming branches for this deployment.
2. In the existing **SmartSoft** Render project, choose **Create new service → Web Service**. Connect that repository and branch.
3. Choose **Docker**. If the repository root is SmartSoft, leave **Root Directory** blank, **Dockerfile Path** `./Dockerfile`, **Docker Build Context Directory** `.`. If SmartSoft is nested in the repository, set Root Directory to that relative SmartSoft folder; the Dockerfile/context are then relative to it. Keep the Docker command override blank so the image CMD is used.
4. Select **1 CPU / 2 GB RAM** (`1c-2g`). Review the price shown before creating the service. The measured 512 MiB/no-swap container was OOM-killed; neither Free nor another 512 MB plan is sufficient for the full demonstration. Choose a nearby region (for example Frankfurt).
5. Set `SMARTSOFT_ENV=production`, `PORT=10000`, `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`. Do **not** upload local hardware/MQTT configuration or secrets. Do not copy the example public URL literally. Render supplies `RENDER_EXTERNAL_URL`; only set `SMARTSOFT_PUBLIC_URL` when adding your actual custom domain (scheme + host, no path).
6. Set **Health Check Path** `/api/health`. Set **Auto-Deploy** to **Off**. No disk, background worker, MQTT service or extra build/start command is required.
7. Only when ready to incur the selected plan's cost and publish the app, click **Deploy Web Service**. Watch build logs for `Verified 1059 exported files; 28 models`, frontend build success and the Waitress startup message. Wait for healthy status.
8. Open the public HTTPS URL. Check `/api/health`, `/api/catalog` (`environment=production`, `local_hardware=false`, 24 gas/CO2 runs), dashboard, all model families, dataset charts, comparisons and thermal replay/fault simulations. Confirm no connectivity navigation or live source option. `/api/thermal/live`, `/api/thermal/control` and `/connectivity` should return 404.
9. Check Render's runtime memory/CPU charts and logs with representative visitors. Local startup/latency figures are not a Render performance guarantee. Future releases remain manual through **Manual Deploy** after you approve them.

Alternatively use **New → Blueprint** with the reviewed `render.yaml`; review its paid `plan: 1c-2g` before applying it. Blueprint creation itself can create/deploy a paid service, so it is also an approval step. `autoDeployTrigger: 'off'` disables later automatic deploys, not the initial service creation.

Official references: [Docker](https://render.com/docs/docker), [Web services / PORT](https://render.com/docs/web-services), [Compute plans](https://render.com/docs/compute-plans), [Blueprint fields](https://render.com/docs/blueprint-spec), [Free limitations](https://render.com/docs/free).
