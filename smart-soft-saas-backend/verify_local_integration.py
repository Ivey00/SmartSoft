"""Verify real trained runs through the existing HTTP API and write a final report."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen

from utils.config import PROJECT_ROOT
from utils.persistence import DEFAULT_RESULTS_ROOT,ExperimentRun
import csv
import math
from datetime import timedelta
from local_training import source_hashes,write_json
from web_api import find_run


def fetch(base,path,payload=None):
    data=json.dumps(payload).encode() if payload is not None else None
    request=Request(base+'/api/'+path,data=data,headers={'Content-Type':'application/json'} if data else {})
    with urlopen(request,timeout=180) as response:
        return json.load(response)


def training_seconds(run):
    if 'training_summary' in run.manifest['artifact_paths']:
        data=json.loads(run.read_artifact('training_summary').read_text(encoding='utf-8'))
        return data.get('training_and_validation_seconds',data.get('training_seconds'))
    if 'fit_diagnostics' in run.manifest['artifact_paths']:
        data=json.loads(run.read_artifact('fit_diagnostics').read_text(encoding='utf-8'))
        return data.get('timing',{}).get('total_duration_seconds')
    return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('execution_report',type=Path)
    parser.add_argument('--api',default='http://127.0.0.1:8765')
    args=parser.parse_args()
    root=args.execution_report.resolve()
    if not root.is_relative_to((PROJECT_ROOT/'datasets/reports/local_training').resolve()):
        raise ValueError('Write verification only inside the local-training report directory.')
    progress=json.loads((root/'progress.json').read_text(encoding='utf-8'))
    baseline=progress['raw_hashes_before']
    catalog=fetch(args.api,'catalog')
    health=fetch(args.api,'health')
    if health['status']!='ok': raise RuntimeError('API health check failed.')
    verified={(r['model_id'],r['dataset_id']):r for r in progress['results'] if r['status']=='VERIFIED'}
    rows=[];inferences=[];comparisons=[];errors=[]
    for task in ('co','nox','so2','o3'):
        dataset=next(d for d in catalog['datasets'] if d['id']==task)
        station=dataset['stations'][0] if dataset['stations'] else ''
        end=datetime.fromisoformat(dataset['end']);start=end-timedelta(days=7)
        selected=[]
        for family in ('linear','cnn','lstm','mlp'):
            try:
                proof=verified[(family,task)]
                record=next(r for r in catalog['runs'] if r['run_id']==proof['run_id'])
                if not record['inference_available']: raise ValueError('Run is not inference-ready in the HTTP catalog.')
                if record['target_unit']!=dataset['unit']: raise ValueError('Target unit mismatch.')
                selected.append(record)
                detail=fetch(args.api,f'runs/{record["run_id"]}?'+urlencode({'partition':'test','station':station,'start':start.isoformat(),'end':end.isoformat()}))
                if not detail['predictions'] or detail['filtered_samples']<=0: raise ValueError('Empty real test chart data.')
                example=proof['historical_inference']
                result=fetch(args.api,'inference',{'run_id':record['run_id'],'station':example['station'],'timestamp':example['timestamp']})
                if not result['prediction_available']: raise ValueError('Native HTTP inference is unavailable at its verified validation endpoint.')
                if not math.isclose(result['estimated_concentration'],example['saved_prediction'],rel_tol=2e-5,abs_tol=2e-4):
                    raise ValueError('HTTP inference differs from the verified saved prediction.')
                inferences.append(result)
                artifact=fetch(args.api,f'artifact/{record["run_id"]}/metrics')
                if artifact['test']['metrics']!=record['metrics']['test']['metrics']: raise ValueError('Downloaded metrics differ from the catalog.')
                run=find_run(record['run_id']);metrics=record['metrics']['test']['metrics']
                rows.append({'model':family,'pollutant':task,'status':'VERIFIED','unit':record['target_unit'],
                    'mae':metrics['mae'],'mse':metrics['mse'],'rmse':metrics['rmse'],'r2':metrics['r2'],
                    'training_seconds':training_seconds(run),'api_inference_ms':result['execution_ms'],
                    'run_id':record['run_id'],'artifact_path':str(run.directory.relative_to(PROJECT_ROOT))})
                print(f'HTTP VERIFIED {family}/{task}: {record["run_id"]}',flush=True)
            except Exception as exc:
                errors.append({'model':family,'task':task,'error':str(exc)});print(f'HTTP ERROR {family}/{task}: {exc}',flush=True)
        if len(selected)==4:
            for partition in ('validation','test'):
                try:
                    query={'dataset':task,'partition':partition,'station':station,'runs':','.join(r['run_id'] for r in selected)}
                    if partition=='test': query.update(start=start.isoformat(),end=end.isoformat())
                    comparison=fetch(args.api,'comparison?'+urlencode(query))
                    if len(comparison['runs'])!=4 or not comparison['series']: raise ValueError('Incomplete four-model comparison.')
                    comparisons.append({'task':task,'partition':partition,'models':4,'filtered_samples':comparison['samples'],'station':station})
                except Exception as exc: errors.append({'task':task,'partition':partition,'error':str(exc)})
        quality=fetch(args.api,'quality?'+urlencode({'dataset':task}))
        if not quality['review']: errors.append({'task':task,'error':'Original data quality report missing.'})
    after=source_hashes()
    if after!=baseline: errors.append({'error':'Raw dataset hashes changed.'})
    write_json(root/'http_verification.json',{'verified_at':datetime.now(timezone.utc).isoformat(),
        'api':args.api,'health':health,'rows':rows,'inference_responses':inferences,'comparisons':comparisons,
        'catalog_warnings':catalog['warnings'],'raw_hashes_unchanged':after==baseline,'errors':errors,
        'status':'PASS' if len(rows)==16 and len(comparisons)==8 and not errors and not catalog['warnings'] else 'FAIL'})
    if rows:
        with (root/'final_results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    env=json.loads((root/'environment.json').read_text(encoding='utf-8'))
    lines=['# SmartSoft: real local model training and integration','',
        f"Environment: Python {env['python'].split()[0]}; PyTorch {env['torch']}; scikit-learn {env['framework_versions']['scikit-learn']}; NumPy {env['framework_versions']['numpy']}; pandas {env['framework_versions']['pandas']}; CPU; CUDA available: {env['cuda_available']}.",
        '',f"Available at start: {env.get('available_ram_gib',0):.2f} GiB RAM; {env['free_disk_gib']:.2f} GiB disk. Frameworks were reused without upgrading; pip check: {env['dependency_check']}",
        '', 'Windows CIM resource queries were denied by the execution sandbox. The recorded RAM/disk/CPU values were obtained successfully through Win32 memory status, filesystem disk usage and the runtime CPU counter.',
        '', 'Original team architectures and validation-selected configurations were preserved. Existing LSTM checkpoints were reused. No hyperparameter tuning used test scores.',
        '', '| Model | Pollutant | Status | Test RMSE | Test R² | Unit | Artifact path |','|---|---|---|---:|---:|---|---|']
    for row in rows:
        lines.append(f"| {row['model']} | {row['pollutant']} | {row['status']} | {row['rmse']:.6f} | {row['r2']:.6f} | {row['unit']} | {row['artifact_path']} |")
    lines+=['','## Recorded timings','',
            '| Model | Pollutant | Training + validation / OLS fit (s) | Native HTTP inference execution (ms) |',
            '|---|---|---:|---:|']
    for row in rows:
        seconds=row['training_seconds']
        seconds=f'{seconds:.3f}' if seconds is not None else 'Unavailable'
        lines.append(f"| {row['model']} | {row['pollutant']} | {seconds} | {row['api_inference_ms']:.3f} |")
    lines+=['','## Timing and reproducibility','',
        '`final_results.csv` includes MAE, MSE, RMSE, R², actual recorded training/validation (or OLS fit) duration, and measured HTTP inference execution time for each run. HTTP execution time includes first-use restoration when applicable; it is distinct from the pure forward timings in neural artifacts.',
        '', 'Full framework versions and resource checks: `environment.json`. Full training/export/reload logs: `logs/`. Exact worker commands: `*_command.json`. Per-run metrics/hash/label/inference verification: `<model>_<task>.json`. Native API responses and comparison checks: `http_verification.json`.',
        '', 'PowerShell activation, original configurations, execution/recovery, verification and app startup: `docs/local_training.md`.',
        '', '## Scientific observations','',
        'Metrics use complete accepted benchmark windows in physical units. Prediction coverage does not represent all raw source hours. Statistical flags remain candidates, not confirmed sensor failures. Negative R² and negative estimates are retained honestly. MLP SO₂ is diagnostic-only; no automatic fallback is enabled. The test set remains excluded from fitting and configuration selection.',
        '', '## Integration','',
        f'{len(rows)}/16 model/task combinations passed HTTP discovery, nonempty saved prediction-chart data, metrics downloads, and native inference. {len(comparisons)}/8 task/split comparisons passed exact four-model alignment checks.',
        '', f'Raw files unchanged: {after==baseline}; catalog artifact warnings: {len(catalog["warnings"])}. Frontend browser verification is recorded separately in browser_tests.json. ESP32/MQTT remain pending and historical mode stays visible.',
        '', '## Errors','']
    lines.extend([json.dumps(error,ensure_ascii=False) for error in errors] or ['None.'])
    (root/'final_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if errors or len(rows)!=16 or len(comparisons)!=8 or catalog['warnings']: raise SystemExit(1)


if __name__=='__main__': main()
