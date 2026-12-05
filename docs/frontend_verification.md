# Frontend verification — 3 December 2026

The final production build passes TypeScript compilation and Vite bundling. The Microsoft Edge browser suite passes all four scenarios, covering eight-page navigation, source and station filters, pagination, explicit empty states, mobile layout without horizontal overflow, real historical LSTM inference, all four model-family selections, missing-artifact states, comparison controls and residual distributions. Captured page and console errors are empty.

The shared backend regression tests pass (201 existing tests, included in the successful 219-test regression run). All 22 API/bridge tests pass across the final integration run and targeted checks. Additional regression cases cover original JSON artifact downloads, all-family prediction alignment with missing-hour gaps, refusal of inconsistent actual targets despite claimed matching hashes, and cancelled client requests. There are no outstanding test failures. An initial Windows extended-path fixture mismatch was resolved by using a regular project-local test directory; initial browser cold-load timing uses a 30-second assertion timeout. Requests cancelled during navigation do not attempt a second HTTP response.

All 13 raw CSV SHA-256 values match the preserved quality-review inventory. No raw dataset or model implementation was modified. No models were trained or refitted. No branch switch, commit or push was performed by the agent.

## Verified local capabilities and limits

- All four original inference classes import independently: `LinearSensor`, `CNNInference`, `LSTMPredictor`, `MLPInference`. Their short `model`/`config` imports do not replace each other's modules.
- Real LSTM CO historical inference succeeds through the UI using the original checkpoint and fitted preparation. The frontend distinguishes its estimate from the physical measurement and records actual execution time.
- The local catalog contains the original LSTM runs. CNN, Linear Regression and MLP implementations and documentation are present, but their original ignored `results` folders are absent. End-to-end inference and score verification for these three families remain dependent on provisioning their authors' artifacts; the interface states this explicitly.
- All-family bridge normalization, state reset, target exclusion and exact comparison boundaries are covered by integration fixtures; fixtures never populate the production catalog.
- MLP fallback is disabled; SO₂ remains diagnostic-only; negative model estimates are retained with an explicit warning. Linear Regression has no fabricated epoch curve.
- The real metrics JSON download returns HTTP 200 and preserves the original bytes. Local catalog artifact warnings are empty.
- ESP32/MQTT remain pending. This is a local research service; no website was published.

Run and artifact provisioning instructions are in `smart-soft-saas-frontend/README.md`. The API serves the production build at `http://127.0.0.1:8765`.
