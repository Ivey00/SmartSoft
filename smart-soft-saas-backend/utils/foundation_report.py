"""Consolidate actual verification evidence; no benchmark model results invented."""

import importlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import xml.etree.ElementTree as ET

from .config import DATASETS_DIR, PROJECT_ROOT
from .preprocessing_reports import _source_hashes
from .persistence import discover_runs


def generate_foundation_report() -> Path:
    reports=DATASETS_DIR/'reports'
    baseline_path=PROJECT_ROOT/'.cache/foundation/raw_baseline_hashes.json'
    if not baseline_path.exists(): baseline_path=reports/'data_quality_review/source_hashes.json'
    if not baseline_path.exists(): raise FileNotFoundError('An initial raw-source SHA256 baseline is required; do not invent successful integrity verification.')
    baseline=json.loads(baseline_path.read_text(encoding='utf-8-sig'))
    current=_source_hashes()
    if len(baseline)!=13 or baseline!=current: raise RuntimeError('Raw CSV SHA256 values disagree with the baseline.')
    xml_path=PROJECT_ROOT/'.cache/foundation/final_tests.xml'
    if not xml_path.exists(): raise FileNotFoundError('Run the full pytest suite with --junitxml=.cache/foundation/final_tests.xml first.')
    tree=ET.parse(xml_path)
    suites=[tree.getroot()] if tree.getroot().tag=='testsuite' else list(tree.getroot().findall('testsuite'))
    test_result={key:sum(int(suite.attrib.get(key,0)) for suite in suites) for key in ('tests','failures','errors','skipped')}
    test_result['seconds']=sum(float(suite.attrib.get('time',0)) for suite in suites)
    if test_result['failures'] or test_result['errors'] or test_result['skipped']:
        raise RuntimeError(f'Final test verification is not complete: {test_result}')
    imports={}
    for name in ('torch','numpy','pandas','scipy','sklearn','joblib','matplotlib','plotly','pytest','statsmodels','seaborn','PIL','nbformat','ipywidgets','anywidget','jupyterlab','notebook','ipykernel','pytest_cov'):
        module=importlib.import_module(name)
        imports[name]=getattr(module,'__version__','import successful')
    import torch
    import sys
    check=subprocess.run([sys.executable,'-m','pip','check'],cwd=PROJECT_ROOT,capture_output=True,text=True)
    if check.returncode: raise RuntimeError(f'pip check failed: {check.stdout}\n{check.stderr}')
    branch=subprocess.run(['git','branch','--show-current'],cwd=PROJECT_ROOT,capture_output=True,text=True,check=True).stdout.strip()
    if branch!='main': raise RuntimeError(f'Expected main branch, found {branch}.')
    environment={'python':platform.python_version(),'imports':imports,'torch_version':torch.__version__,
        'cuda_available':torch.cuda.is_available(),'torch_cuda_version':torch.version.cuda,
        'pip_check':check.stdout.strip(),'branch':branch,'baseline_tests':135,'final_tests':test_result,
        'raw_source_integrity':{'files':13,'baseline':baseline_path.relative_to(PROJECT_ROOT).as_posix(),'unchanged':True},
        'ffmpeg_available':shutil.which('ffmpeg') is not None}
    (reports/'shared_foundation_environment.json').write_text(json.dumps(environment,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    sequence_reports=[json.loads((reports/'time_series'/f'{task}_sequences.json').read_text(encoding='utf-8')) for task in ('co','nox','so2','o3')]
    cases=tree.getroot().findall('.//testcase')
    passing_names=[case.attrib.get('name','') for case in cases if case.find('failure') is None and case.find('error') is None and case.find('skipped') is None]
    leakage_verified=all(any(name.startswith(prefix) for name in passing_names) for prefix in (
        'test_leakage_changes_to_validation_and_test_do_not_change_training','test_causality_with_fixed_fitted_parameters',
        'test_real_pipeline_and_adapter_alignment','test_real_dongsi_outage_cannot_be_bridged_by_optional_histories',
        'test_end_to_end_shared_interfaces_with_explicit_synthetic_predictions'))
    if not leakage_verified: raise RuntimeError('Required integration/leakage tests are missing from the test evidence.')
    additions=['data_split.py','data_pipeline.py','time_series.py','model_adapters.py','time_series_reports.py','metrics.py',
        '_chart_data.py','visualization.py','animations.py','demo_data.py','visualization_demo.py','supervision.py','fault_simulation.py',
        'supervision_demo.py','result_schema.py','persistence.py','persistence_demo.py','foundation_report.py']
    tests=['test_data_split.py','test_time_series.py','test_data_pipeline.py','test_model_adapters.py','test_metrics.py',
           'test_visualization.py','test_animations.py','test_supervision.py','test_fault_simulation.py','test_result_schema.py',
           'test_persistence.py','test_shared_foundation_integration.py']
    lines=['# SmartSoft — completed shared backend foundation (Steps 05–09)','',
        f"Verified on `{branch}` using Python {platform.python_version()}. Baseline: 135 passing tests. Final: **{test_result['tests']} passing tests**, no failures/errors/skips. All **13 raw CSV SHA256 values are unchanged**. No model architecture, actual model training, final model evaluation, frontend/API, or device communication was implemented. Nothing was committed or pushed.",'',
        '## Step 05 — shared benchmark preparation','',
        'Shared 70/15/15 unique-timestamp intervals precede target filtering and apply globally across PRSA stations. Training-only preprocessing and explicit engineered-schema scaling support 14/18 features. Every partition resets context. Window=24, stride=1, horizon=0 (same-hour soft sensing). Inputs are finite, station/partition/hourly boundaries respected, missing intermediate labels allowed, and missing endpoint labels rejected. Targets are never imputed; anomalies remain flag-only. Long input outages are not artificially repaired.','',
        '| Task | Validation starts | Test starts | Train sequences | Validation sequences | Test sequences | Features |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for r in sequence_reports:
        lines.append(f"| {r['dataset_id']} | {r['split']['validation_start']} | {r['split']['test_start']} | {r['partitions']['train']['sequences']:,} | {r['partitions']['validation']['sequences']:,} | {r['partitions']['test']['sequences']:,} | {r['feature_count']} |")
    lines.extend(['','Adapters are shape-only views of identical supervised sample IDs and metadata. LSTM `(N,24,14/18)`, CNN `(N,14/18,24)`, MLP/Linear Regression `(N,336/432)`. Flattening is oldest-time-first, canonical feature order inside each time step. PyTorch DataLoader uses the tested map-style wrapper; CPU execution is verified.','',
        '| Task | Partition | Observations | Candidates | Accepted | Rejected |', '| --- | --- | ---: | ---: | ---: | ---: |'])
    for r in sequence_reports:
        for name,part in r['partitions'].items():
            lines.append(f"| {r['dataset_id']} | {name} | {part['observations']:,} | {part['candidates']:,} | {part['sequences']:,} | {sum(part['exclusive_rejections'].values()):,} |")
    lines.extend(['','| Task | Partition | Incomplete tail window | Target outside partition | Temporal gap | Non-finite input history | Missing/non-finite target |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: |'])
    for r in sequence_reports:
        for name,part in r['partitions'].items():
            reasons=part['exclusive_rejections']
            lines.append(f"| {r['dataset_id']} | {name} | {reasons['incomplete_window']:,} | {reasons['target_outside_partition']:,} | {reasons['temporal_gap']:,} | {reasons['nonfinite_input_history']:,} | {reasons['missing_or_nonfinite_target']:,} |")
    lines.extend(['','Exclusive rejection reasons follow priority: incomplete fixed window, unavailable future target (positive horizons only), temporal gap, non-finite input history, unavailable/non-finite target. They sum to rejected candidates. Overlapping diagnostics, with explicit bounds, are separately recorded in dataset JSONs and must not be added as unique exclusions. Per-station counts/available labels and full shapes are in [time-series reports](time_series/time_series_summary.md).','',
        '| Task | Training resident numerical arrays (MiB) | Hypothetical materialized training inputs only (MiB) |', '| --- | ---: | ---: |'])
    for r in sequence_reports:
        memory=r['partitions']['train']['memory']
        lines.append(f"| {r['dataset_id']} | {memory['resident_array_bytes']/1024**2:.3f} | {memory['materialized_input_bytes']/1024**2:.3f} |")
    lines.extend(['','These estimates exclude retained pandas preprocessing/feature frames, source caches, and Python/runtime overhead. Only one contiguous input matrix plus indices is stored; overlapping windows are not materialized by default. A 256 MiB explicit materialization guard prevents accidental large allocations; data and sample counts are never silently truncated. Fitted preprocessing/scalers/schema are persisted under `time_series/artifacts/<task>` without sequence arrays. Four offline training-only sliding-window HTML demonstrations share a local Plotly bundle; no prediction animation on real untrained models is generated.','',
        '## Step 06 — evaluation contracts','',
        'MAE, MSE, RMSE, recorded-reference-range NRMSE, R², Pearson r, mean bias, median absolute error and maximum absolute error are implemented. Residual is actual minus predicted; positive mean bias means underprediction. Physical units are restored before metrics. Undefined metrics are null with explanations. Failed predictions and coverage are explicit; strict mode can raise. Pooled, station macro and sample-weighted summaries remain distinct. Rankings require identical sample IDs/actuals/dataset/units and full coverage; NRMSE reference denominators must agree. Acceptance criteria are caller-defined and return NOT_CONFIGURED when absent. Timing utilities record CPU/CUDA methodology, warmups, per-call/sample latency and throughput; CUDA synchronization is implemented but cannot be hardware-tested here. Parameter count and serialized-size helpers inspect supplied actual objects. [Synthetic numerical example](metrics_demo.json) is not trained-model performance.','',
        '## Step 07 — scientific visualization and animations','',
        'Matplotlib PNG/optional SVG diagnostics cover recorded train/validation loss, learning rate, best/early-stop epochs, physical actual/predicted series/scatter/ideal line, residual time/histogram/Q-Q, absolute errors, station distributions/metrics, input correlations, split intervals, aligned model/metric comparisons, and missing/anomaly markers. Plotly animations cover prediction evolution, recorded training progression, residual evolution, supervision, and matched model comparison. Play/pause/timeline controls, station/date filters, frame limits/stride and visible history bound display cost. Curves are segmented at unsupported gaps and station/partition boundaries. Display subsampling never changes evaluation samples. Offline HTML, PNG previews and Pillow GIF exports were exercised; MP4 export is optional and no FFmpeg installation is added.','',
        '[Synthetic visualization demonstrations](visualization_demo/README.md): no models were trained and no real benchmark scores are claimed.','',
        '- [Consolidated synthetic regression PNG](visualization_demo/synthetic_regression.png)',
        '- [Actual/predicted HTML](visualization_demo/synthetic_actual_vs_predicted.html)',
        '- [Recorded toy training-progress HTML](visualization_demo/synthetic_training_progress.html)',
        '- [Residual HTML](visualization_demo/synthetic_residual_evolution.html)',
        '- [Aligned model-comparison HTML](visualization_demo/synthetic_model_comparison.html)',
        '- [Bounded prediction GIF](visualization_demo/synthetic_actual_vs_predicted.gif)','',
        '## Step 08 — causal supervision','',
        'Independent station state supports residual thresholds, two-sided CUSUM, possible drift/offset/frozen/spike evidence, missing/non-finite/timeout checks, persistence and recovery. Defaults do not invent statistical fault thresholds. Configured CUSUM uses training/designated calibration references and refuses test calibration. Statistical candidates yield SUSPECT; FAULT requires external confirmation. Trusted physical measurements are retained; unavailable/confirmed-fault targets can use a valid trusted estimate only with independent input/context health. Original missing-input masks can conservatively veto publication even when preprocessing produced a finite filled value. Missing inputs never trigger fabricated substitutes. Residual monitoring is unavailable without both measurement and independently valid estimate. One-to-one event overlap, false alarms, precision/recall/F1, detection/alarm-recovery delay, fault coverage and availability are implemented only for reliable provided ground truth.','',
        'All six injected fault types are demonstrated on copies of synthetic signals. Demo k/h and physical thresholds are illustrative, not validated SmartSoft settings. No real-data fault performance is claimed. [Synthetic supervision figures and descriptions](supervision_demo/README.md), [interactive supervision HTML](supervision_demo/synthetic_supervision.html), [offset/CUSUM/status PNG](supervision_demo/synthetic_offset.png), and [synthetic event evaluation JSON](supervision_demo/synthetic_event_evaluation.json).','',
        '## Step 09 — portable result persistence','',
        'Versioned schema 1.0 standardizes manifests, physical predictions, recorded iterative histories, fitted preprocessing/scalers and model-framework-dependent state artifacts. UUID-suffixed runs never overwrite previous runs silently. Statuses CREATED/RUNNING/COMPLETED/FAILED are explicit. Manifests record provenance, hashes, configurations, feature order, units, split/window/horizon and applicable artifacts. Predictions preserve alignment; absent history/checkpoints/metrics are not fabricated. Torch tensor state dictionaries use weights-only loading; joblib is trusted-only. Compatibility checks validate dataset, order, dimensions, window/horizon and preprocessing. Relative paths, traversal, Windows reserved names and symlink escapes are guarded; reads verify artifact hashes. Discovery/index utilities support future frontend consumption without hardcoded paths. Synthetic demonstrations use a separate tree and are excluded from normal discovery.','',
        '[Shared schema documentation](../../docs/experiment_schema.md) and [synthetic persistence demonstration](persistence_demo/README.md). Real-model experiment records discovered: '+str(len(discover_runs()))+'; discovery alone would not establish that a model was trained.','',
        '## Files created and modified','',
        'New utility modules under `smart-soft-saas-backend/utils`: '+', '.join(f'`{name}`' for name in additions)+'.','',
        'New tests under `tests`: '+', '.join(f'`{name}`' for name in tests)+'. Existing scaling tests were extended. `utils/config.py`, `utils/scaling.py`, `utils/README.md`, root `.gitignore` and direct requirements were updated backward-compatibly. Root `README.md`, `configs/shared_benchmark.json`, `docs/experiment_schema.md`, and resolved `requirements-lock.txt` were added. Generated reports/demos are under `datasets/reports/` and fitted preparation artifacts are ignored by Git.','',
        '## Verification evidence','',
        f"Full suite: {test_result['tests']} tests passed in {test_result['seconds']:.2f}s; failures={test_result['failures']}, errors={test_result['errors']}, skipped={test_result['skipped']}. The suite includes real preparation smoke tests for all four tasks, actual Dongsi outage checks, training-only fitting and fixed-parameter future-change causality tests, lazy sample identity/shape checks, and synthetic end-to-end metrics/charts/supervision/persistence integration.",'',
        'Raw digests match their initial source baseline; the initial broad CSV inventory also included generated report CSVs, so the raw-source comparison explicitly selects the 13 named immutable source files and preserves their initial digests. No raw dataset or professor reference file was modified. Anomaly thresholds and flag-only preprocessing remain unchanged.','',
        f"Python {environment['python']}; PyTorch {environment['torch_version']}; CUDA available: {environment['cuda_available']}; pip check: {environment['pip_check']}. All declared primary library imports succeeded; [complete environment evidence](shared_foundation_environment.json). `requirements-lock.txt` records the resolved installation. CPU tensor serialization and DataLoader compatibility were exercised. CUDA execution and optional MP4 rendering are not claimed as tested on unavailable hardware/tools.",'',
        '## Reproduce from the SmartSoft root','', '```powershell',
        "$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')",
        '.\\.venv\\Scripts\\python.exe -m pip check',
        '.\\.venv\\Scripts\\python.exe -m utils.time_series_reports',
        '.\\.venv\\Scripts\\python.exe -m utils.visualization_demo',
        '.\\.venv\\Scripts\\python.exe -m utils.supervision_demo',
        '.\\.venv\\Scripts\\python.exe -m utils.persistence_demo',
        '.\\.venv\\Scripts\\python.exe -m pytest -q --junitxml=.cache/foundation/final_tests.xml',
        '.\\.venv\\Scripts\\python.exe -m utils.foundation_report','```','',
        '## Assumptions, limitations, and next boundary','',
        'The benchmark uses source-clock hourly timestamps, same-hour sensing, and conservative partition resets. Optional positive horizons are supported but not used in primary reports. Alternative feature/window settings are validation-only experiments until the shared benchmark is established. Missing values remain unavailable; model sample eligibility is explicit. Synthetic demonstrations cannot establish real sensor-failure detection or model accuracy. Supervision needs independent inputs and model applicability information supplied by a caller; finite predictions alone do not prove reliability. Event metrics assume reliable annotations and explicit episode matching. Source caches and retained DataFrames add memory beyond numeric-array estimates. Full sequence materialization and actual training remain deliberate future operations.','',
        'No critical implementation blocker remains. CPU-only PyTorch/CUDA unavailability and optional FFmpeg absence are recorded limitations, not hidden successes. Stop here: Step 10 frontend setup requires user approval.',''])
    destination=reports/'shared_foundation_summary.md'
    destination.write_text('\n'.join(lines),encoding='utf-8')
    print(destination)
    return destination


if __name__=='__main__': generate_foundation_report()
