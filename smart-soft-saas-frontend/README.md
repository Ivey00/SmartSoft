# Smart Sensors control room

React + TypeScript + Vite frontend, Apache ECharts scientific charts and a small local Python transport over the existing shared backend. All four team interfaces are integrated: CNN, Linear Regression, LSTM and MLP. This application uses real historical CSV data and discovered local experiment artifacts. ESP32/MQTT are explicitly pending. Smoke experiments never enter benchmarks. No models are trained by this interface.

## Run the application (PowerShell)

From the SmartSoft root, use `.Start-SmartSoft.ps1 -Build` after frontend changes, or `.Start-SmartSoft.ps1` for normal startup. Open `http://127.0.0.1:8765` and keep that PowerShell window open. Press **Ctrl+C** in it to stop. Alternatively, run `.Stop-SmartSoft.ps1` from another PowerShell window; it stops only a verified SmartSoft backend in this project. Restart after Python code changes and use **Ctrl+F5** in the browser. An already-running Python process retains its old task registry, so Refresh alone cannot install the CO₂ update.

From the **SmartSoft project root**:

```powershell
cd smart-soft-saas-frontend
npm.cmd ci
npm.cmd run build
cd ..
.\.venv\Scripts\python.exe smart-soft-saas-backend\web_api.py
```

Open **http://127.0.0.1:8765**. Keep PowerShell running. Stop with `Ctrl+C`. After the first successful install/build, only the last Python command is needed. Dependencies already installed in this checkout can use `npm.cmd run build` directly.

The first source load and first model restoration can take several seconds. Do not refresh during initial inference. The API needs the existing project `.venv`, raw CSVs and local saved experiment folders. Missing artifacts show unavailable states; models and outputs are never fabricated. Other team members must obtain the ignored experiment artifacts separately to view those results.

## Bring the team's results into the interface

To generate the missing results locally with the team's original implementations, use the controlled sequential campaign in [docs/local_training.md](../docs/local_training.md). It preserves existing valid checkpoints and records real training/evaluation/reload reports; it does not replace the models with fixtures.

Model implementations are tracked in Git; generated runs and weights are ignored. Merging a model branch supplies its code, not its local training outputs. Obtain each author's original `results` folder and copy it into its matching directory:

```text
smart-soft-saas-backend/smart-sensors-models/
  CNN/results/<dataset>/<run_id>/
  LINEAR-REGRESSION/results/<dataset>/<run_id>/
  LSTM/results/<dataset>/<run_id>/
  MLP/results/<dataset>/<run_id>/
```

Each run needs `manifest.json` and its registered artifacts at their original relative paths. Evaluation needs the original metrics and prediction exports. Inference additionally needs the checkpoint and four fitted preparation artifacts. Do not rename files, edit hashes, substitute another scaler, or manually type README scores into benchmark records. Restart the API after updating code; use **Refresh** after copying artifacts. The global **Model family** selector switches all model-specific views.

The System Information screen shows the actual inference class, ordered tensor layout, team README and provisioning contract. Comparison checks sample/target hashes, benchmark configuration and exact prediction rows. MLP fallback remains disabled, including diagnostic-only SO₂. Negative estimates remain visible with a warning. Linear Regression has no artificial epoch curve. The adapter isolates the families' short Python module imports and resets streaming inference between independent historical requests.

## Development

Keep the Python API running in one PowerShell window. In a second window:

```powershell
cd smart-soft-saas-frontend
npm.cmd run dev
```

Open **http://127.0.0.1:5173**. Vite proxies `/api` to port 8765. Refresh reloads application queries, including the model inventory. Port 8765 serves the last production build; port 5173 supports live frontend edits.

## Verification

```powershell
# From the SmartSoft root
.\.venv\Scripts\python.exe -m pytest tests\test_web_api.py -q
# With API and production build available
cd smart-soft-saas-frontend
npm.cmd test
```

Browser tests use installed Microsoft Edge. This is a loopback-only research application, without remote hosting, user authentication, or a hardware ingestion transport. Online Google Fonts are optional; system-font fallbacks keep the UI usable offline. HTML scientific exports are downloads and may require the experiment's offline Plotly bundle.

See [the audit and capability mapping](../docs/frontend_integration.md) for scope and scientific constraints.
