# Smart Sensors control room

React + TypeScript + Vite frontend, Apache ECharts scientific charts and a small local Python transport over the existing shared backend. This application uses real historical CSV data and local saved LSTM runs. ESP32/MQTT are explicitly pending. Smoke experiments never enter benchmarks. No models are trained by this interface.

## Run the application (PowerShell)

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
