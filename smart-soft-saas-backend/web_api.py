r"""Local SmartSoft frontend adapter. Never writes datasets or trains a model.

Run from the project root: .\.venv\Scripts\python.exe smart-soft-saas-backend\web_api.py
"""
from __future__ import annotations

import argparse
import os
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import mimetypes
from pathlib import Path
import platform
import sys
from threading import Lock
import time
import traceback
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pandas as pd

from utils.config import PROJECT_ROOT, ASSET_ROOT, get_dataset_config
from utils.data_loader import load_dataset, PRSA_STATIONS
from utils.persistence import DEFAULT_RESULTS_ROOT, MODEL_DIRECTORIES, ExperimentRun, read_predictions
from model_bridge import create_predictor, implementation_info, inference_readiness, replay_history, inference_context_rows
from app_environment import environment, is_production, capabilities, low_memory, release_memory

FRONTEND = Path(os.environ.get('SMARTSOFT_FRONTEND_DIR',str(PROJECT_ROOT/'smart-soft-saas-frontend/dist'))).resolve()
REPORTS = ASSET_ROOT / 'datasets' / 'reports'
LABELS = {'co': 'CO', 'nox': 'NOx', 'so2': 'SO₂', 'o3': 'O₃','co2':'CO₂','co2_esp32':'CO₂'}
MODEL_LABELS = {'linear': 'Linear Regression', 'cnn': 'CNN', 'lstm': 'LSTM', 'mlp': 'MLP'}
INFERENCE_LOCK = Lock()


def json_safe(value):
    if isinstance(value, dict): return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [json_safe(v) for v in value]
    if isinstance(value, (pd.Timestamp, np.datetime64)): return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic): return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    if value is pd.NA or value is pd.NaT: return None
    return value


def report(task, suffix):
    path = REPORTS / suffix.format(task=task)
    if task.startswith('co2') and any(part in suffix for part in ('data_quality_review','feature_engineering','time_series')):
        kind='review' if 'data_quality_review' in suffix else 'features' if 'feature_engineering' in suffix else 'sequences'
        path=REPORTS/'co2'/f'{task}_{kind}.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def observations(task, station=None):
    config = get_dataset_config(task)
    frame = load_dataset(task,station=station) if station is not None else load_dataset(task)
    # A display copy only. Use the task's explicit missing marker policy.
    for name in (*config.feature_columns, config.target_column):
        frame[name] = frame[name].replace(list(config.missing_value_markers), np.nan)
    return frame.replace([np.inf, -np.inf], np.nan)


def comparison_group(manifest, metrics):
    """An explicit comparable cohort; missing alignment proofs never qualify."""
    if not metrics.get('sample_alignment_sha256') or not metrics.get('actual_values_sha256'):
        return None
    fields = ('dataset_id','target_name','target_unit','feature_names','window_size',
              'prediction_horizon','split_boundaries','preprocessing_configuration',
              'feature_configuration','scaling_configuration')
    signature = {key:manifest.get(key) for key in fields}
    signature.update({key:metrics[key] for key in ('sample_alignment_sha256','actual_values_sha256')})
    return hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()


def _scan_inventory():
    records = []
    warnings = []
    for file in sorted(DEFAULT_RESULTS_ROOT.glob('*/results/*/*/manifest.json')):
        try:
            if not file.resolve().is_relative_to(DEFAULT_RESULTS_ROOT.resolve()): raise ValueError('Run escapes the trusted model root.')
            run = ExperimentRun(file.parent)
            manifest = run.manifest
            if file.parents[3].name != MODEL_DIRECTORIES.get(manifest['model_id']):
                raise ValueError('Model family disagrees with its results directory.')
            if manifest['synthetic_demo']: continue
            smoke = bool((manifest.get('training_configuration') or {}).get('smoke')) or 'SMOKE ONLY' in manifest.get('objective','').upper()
            metrics = json.loads(run.read_artifact('metrics').read_text(encoding='utf-8')) if 'metrics' in manifest['artifact_paths'] else {}
            available, reason = inference_readiness(run)
            records.append({**manifest, 'smoke':smoke, 'metrics':metrics,
                            'inference_available':available and not smoke, 'inference_unavailable_reason':reason,
                            'comparison_groups':{key:comparison_group(manifest,m) for key,m in metrics.items()}})
        except (ValueError,FileNotFoundError,OSError,KeyError) as exc:
            warnings.append({'path':file.relative_to(DEFAULT_RESULTS_ROOT).as_posix(),'message':str(exc)})
    return sorted(records,key=lambda r:r['created_at'],reverse=True), warnings


@lru_cache(maxsize=1)
def _production_inventory():
    # Deployment assets are immutable and hash-verified on unpack/load.
    return _scan_inventory()


def inventory():
    return _production_inventory() if is_production() else _scan_inventory()


def runs():
    return inventory()[0]


def find_run(run_id):
    # Only discoverable local manifests; never accept a client-provided path.
    matches = [path.parent for path in DEFAULT_RESULTS_ROOT.glob('*/results/*/*/manifest.json')
               if path.parent.name == run_id and path.resolve().is_relative_to(DEFAULT_RESULTS_ROOT.resolve())]
    if len(matches) == 1:
        run = ExperimentRun(matches[0])
        if run.manifest['run_id'] == run_id and not run.manifest['synthetic_demo']: return run
    raise ValueError('Unknown saved experiment.')


@lru_cache(maxsize=2)
def _station_catalog(task):
    """Exact full-archive metadata, reduced one station at a time (no sampling)."""
    c=get_dataset_config(task)
    stations=sorted(PRSA_STATIONS)
    result=None;rows=missing=0;start=end=None
    for station in stations:
        f=observations(task,station)
        rows+=len(f);missing+=int(f[c.target_column].isna().sum())
        lo,hi=f.timestamp.min(),f.timestamp.max()
        start=lo if start is None else min(start,lo)
        end=hi if end is None else max(end,hi)
        if result is None:
            valid=f.loc[f[c.target_column].notna(),'timestamp']
            result=dict(id=task,label=LABELS[task],source=c.source_name,target=c.target_column,
                pollutant_id=task,profile=None,profile_label=None,unit=c.target_unit,
                features=list(c.feature_columns),stations=stations,station=station,
                latest=f[c.target_column].iloc[-1],latest_timestamp=f.timestamp.iloc[-1],
                last_valid_timestamp=valid.iloc[-1] if len(valid) else None,
                trend=f.tail(72)[['timestamp',c.target_column]].rename(columns={c.target_column:'value'}).to_dict('records'))
            del valid
        del f
        release_memory()
    result.update(rows=rows,start=start,end=end,missing_target_pct=missing/rows*100)
    return result


def catalog():
    records, warnings = inventory()
    tasks = []
    for task, label in LABELS.items():
        c = get_dataset_config(task)
        try:
            if low_memory() and c.station_column:
                tasks.append(_station_catalog(task))
                continue
            f = observations(task)
        except (FileNotFoundError,ValueError,OSError) as exc:
            if not task.startswith('co2'): raise
            warnings.append({'path':c.source_path.relative_to(PROJECT_ROOT).as_posix(),
                             'message':f'CO2 source unavailable for {task}; original tasks remain available. {exc}'})
            continue
        station = str(f.station.iloc[0]) if 'station' in f else None
        single = f[f.station == station] if station else f
        latest = single.iloc[-1]
        valid = single.dropna(subset=[c.target_column])
        recent = single.tail(72)
        tasks.append(dict(id=task, label=label, source=c.source_name, target=c.target_column,
            pollutant_id='co2' if task.startswith('co2') else task,
            profile='esp32' if task=='co2_esp32' else 'full' if task=='co2' else None,
            profile_label='B · ESP32-compatible' if task=='co2_esp32' else 'A · Full-feature' if task=='co2' else None,
            unit=c.target_unit, rows=len(f), features=list(c.feature_columns),
            stations=sorted(f.station.unique().tolist()) if 'station' in f else [],
            start=f.timestamp.min(), end=f.timestamp.max(), station=station,
            latest=latest[c.target_column], latest_timestamp=latest.timestamp,
            last_valid_timestamp=valid.timestamp.iloc[-1] if len(valid) else None,
            missing_target_pct=float(f[c.target_column].isna().mean()*100),
            trend=recent[['timestamp', c.target_column]].rename(columns={c.target_column:'value'}).to_dict('records')))
    return dict(version='1.0.0', mode='historical', environment=environment(), capabilities=capabilities(), datasets=tasks, runs=records,
                models=[{'id': k, 'label': v, **implementation_info(k),
                         'trained_tasks':sorted({r['dataset_id'] for r in records if r['model_id'] == k and not r['smoke'] and r['status']=='COMPLETED' and 'model_checkpoint' in r['artifact_paths']}),
                         'evaluated_tasks':sorted({r['dataset_id'] for r in records if r['model_id'] == k and not r['smoke'] and r['metrics']}),
                         'inference_tasks':sorted({r['dataset_id'] for r in records if r['model_id'] == k and r['inference_available']})} for k,v in MODEL_LABELS.items()],
                hardware={'status':'PENDING', 'devices':[], 'broker':None, 'topics':[]},
                python=platform.python_version(), source_count=len({d['source'] for d in tasks}), warnings=warnings,
                co2_summary=report('co2','co2/experiment_summary.json'))


def select_frame(task, query):
    station = query.get('station', [''])[0]
    config=get_dataset_config(task)
    if low_memory() and config.station_column:
        station=station or sorted(PRSA_STATIONS)[0]
        f=observations(task,station)
    else:f = observations(task)
    if 'station' in f:
        station = station or str(f.station.iloc[0])
        if station not in set(f.station): raise ValueError('Unknown station.')
        f = f[f.station == station]
    elif station: raise ValueError('This dataset has no station selector.')
    start, end = query.get('start', [''])[0], query.get('end', [''])[0]
    if start and end and pd.Timestamp(start) > pd.Timestamp(end): raise ValueError('Start must precede end.')
    if start: f = f[f.timestamp >= pd.Timestamp(start)]
    if end: f = f[f.timestamp <= pd.Timestamp(end)]
    return f, station or None


def bounded_int(query, name, default, maximum):
    value = int(query.get(name, [str(default)])[0])
    if not 0 <= value <= maximum: raise ValueError(f'{name} must be between 0 and {maximum}.')
    return value


def series_records(frame, columns, limit=1800):
    if frame.empty: return []
    if frame.timestamp.duplicated().any(): raise ValueError('Series must contain one station.')
    dense = frame.set_index('timestamp')[columns].reindex(pd.date_range(frame.timestamp.min(), frame.timestamp.max(), freq='h'))
    # Choose contiguous hourly aggregation bins. Any missing value keeps that bin
    # null; never draw a false continuous signal across an unobserved interval.
    width = max(1, int(np.ceil(len(dense)/limit)))
    if width > 1:
        missing = dense.isna().resample(f'{width}h').max()
        dense = dense.resample(f'{width}h').mean().mask(missing)
    dense.index.name = 'timestamp'
    return dense.reset_index().to_dict('records')


def explore(task, query):
    config = get_dataset_config(task)
    f, station = select_frame(task, query)
    column = query.get('column', [config.target_column])[0]
    if column not in f or column in ('timestamp','station'): raise ValueError('Choose an existing measurement column.')
    offset = bounded_int(query, 'offset', 0, 500000)
    size = bounded_int(query, 'limit', 25, 200)
    numeric = f.select_dtypes(include='number')
    values = pd.to_numeric(f[column], errors='coerce').dropna().to_numpy()
    counts, edges = np.histogram(values, bins=24) if len(values) else ([], [])
    missing = [{'feature': col, 'count': int(f[col].isna().sum()), 'percentage': float(f[col].isna().mean()*100) if len(f) else None} for col in f if col not in ('timestamp', 'station')]
    return dict(dataset_id=task, station=station, total=len(f), offset=offset, columns=list(f.columns),
        rows=f.iloc[offset:offset+size].to_dict('records'),
        series=series_records(f, [column]) if column in numeric else [],
        missing=missing, statistics=numeric.describe().to_dict() if len(f) else {},
        histogram={'counts':list(counts), 'edges':list(edges)},
        correlation={'columns':list(numeric.columns), 'values':numeric.corr().to_numpy().tolist()},
        series_note='Hourly values; above 1,800 rows, hourly-bin means. Bins containing missing values remain gaps.',
        unit=config.target_unit if column == config.target_column else measurement_unit(task, column))


def measurement_unit(task, column):
    if task.startswith('co2'):
        return {'CO2':'ppm','Temperature':'°C','Humidity':'%','Noise':'dB','Pressure':'hPa'}.get(column,'source units')
    if task in ('so2','o3'):
        if column in ('PM2.5','PM10','SO2','NO2','CO','O3'): return 'µg/m³'
        return {'TEMP':'°C','DEWP':'°C','PRES':'hPa','RAIN':'mm','WSPM':'m/s','wd':'direction'}.get(column,'source units')
    return {'T':'°C','RH':'%'}.get(column,'source units')


def run_detail(run_id, query):
    run = find_run(run_id)
    result = {'manifest':run.manifest, 'history':[], 'predictions':[], 'filtered_samples':0,
              'residual_histogram': {'counts':[], 'edges':[]}, 'scatter':[]}
    if 'history' in run.manifest['artifact_paths']:
        result['history'] = pd.read_csv(run.read_artifact('history')).to_dict('records')
    if 'predictions' in run.manifest['artifact_paths']:
        f = read_predictions(run)
        partition = query.get('partition', ['test'])[0]
        if partition not in ('train','validation','test'): raise ValueError('Invalid evaluation split.')
        f = f[f.partition == partition]
        station = query.get('station', [''])[0]
        if f.station.notna().any():
            station = station or str(f.station.dropna().iloc[0])
            f = f[f.station == station]
        for key, op in [('start', lambda x,t:x>=t), ('end', lambda x,t:x<=t)]:
            value = query.get(key, [''])[0]
            if value: f = f[op(f.timestamp, pd.Timestamp(value))]
        result['filtered_samples'] = len(f)
        result['predictions'] = series_records(f, ['actual','predicted','residual'])
        finite = f.loc[np.isfinite(f.actual) & np.isfinite(f.predicted)]
        if len(finite):
            counts, edges = np.histogram(finite.residual, bins=30)
            result['residual_histogram'] = {'counts':list(counts), 'edges':list(edges)}
            step = max(1, int(np.ceil(len(finite)/1800)))
            result['scatter'] = finite[['actual','predicted']].iloc[::step].values.tolist()
    return result


def compare_runs(query):
    task = get_dataset_config(query.get('dataset',['co'])[0]).dataset_id
    partition = query.get('partition',['test'])[0]
    if partition not in ('train','validation','test'): raise ValueError('Invalid evaluation split.')
    ids = query.get('runs',[''])[0].split(',')
    if not 1 <= len(ids) <= 4 or len(ids) != len(set(ids)): raise ValueError('Choose one to four distinct saved runs.')
    all_runs = {r['run_id']:r for r in runs()}
    selected = [all_runs.get(identifier) for identifier in ids]
    if any(r is None or r['smoke'] or r['status'] != 'COMPLETED' or r['dataset_id'] != task or not r['metrics'].get(partition) for r in selected):
        raise ValueError('Every comparison run must have a real evaluation for the chosen pollutant and split.')
    groups = [r['comparison_groups'].get(partition) for r in selected]
    if not groups[0] or len(set(groups)) != 1:
        raise ValueError('These runs lack matching sample/target hashes and benchmark configurations; comparison is unavailable.')
    if len({r['model_id'] for r in selected}) != len(selected): raise ValueError('Choose at most one run per model family.')
    merged = None
    identity = None
    summaries = []
    for record in selected:
        run = find_run(record['run_id'])
        f = read_predictions(run)
        f = f[f.partition == partition]
        keys = ['sample_id','timestamp','station','actual']
        check = f[keys].reset_index(drop=True)
        if identity is not None and not check.equals(identity):
            raise ValueError('Saved prediction rows do not agree on exact sample IDs, order, times, stations and actual targets.')
        identity = check
        values = f[['timestamp','station','actual','predicted']].copy().rename(columns={'predicted':record['model_id']})
        if merged is None: merged = values
        else: merged[record['model_id']] = values[record['model_id']].to_numpy()
        summaries.append({'run_id':record['run_id'],'model_id':record['model_id'],'metrics':record['metrics'][partition]})
    station = query.get('station',[''])[0]
    if merged.station.notna().any():
        station = station or str(merged.station.dropna().iloc[0])
        merged = merged[merged.station == station]
    for key,op in [('start',lambda x,t:x>=t),('end',lambda x,t:x<=t)]:
        value = query.get(key,[''])[0]
        if value: merged = merged[op(merged.timestamp,pd.Timestamp(value))]
    return {'dataset_id':task,'partition':partition,'station':station or None,'runs':summaries,
            'samples':len(merged),'series':series_records(merged,['actual',*[r['model_id'] for r in selected]])}


def model_information(model_id):
    if model_id not in MODEL_LABELS: raise ValueError('Unknown model family.')
    info = implementation_info(model_id)
    folder = DEFAULT_RESULTS_ROOT / {'linear':'LINEAR-REGRESSION'}.get(model_id,model_id.upper())
    readme = next((p for p in (folder/'README.MD',folder/'README.md') if p.is_file()),None)
    return {**info, 'model_id':model_id, 'label':MODEL_LABELS[model_id],
            'readme':readme.read_text(encoding='utf-8') if readme else None,
            'required_local_results':f'{folder.relative_to(PROJECT_ROOT).as_posix()}/results/<dataset>/<run_id>/',
            'required_artifacts':['manifest.json','registered metrics/predictions for evaluation',
                                  'registered model checkpoint and all four fitted preparation artifacts for inference'],
            'provisioning':'Obtain the original results folders from the model author and preserve their manifest-relative paths. Refresh the application after provisioning. No training or fitting is triggered.'}


@lru_cache(maxsize=8)
def _cached_predictor(run_id):
    return create_predictor(find_run(run_id))


def predictor(run_id):
    # No resident model cache on a 512 MiB host: load only this request's model.
    return create_predictor(find_run(run_id)) if low_memory() else _cached_predictor(run_id)


def infer(payload):
    run_id = payload.get('run_id')
    run_info = next((r for r in runs() if r['run_id'] == run_id), None)
    if not run_info or not run_info['inference_available']: raise ValueError('Select a completed real model experiment with its trusted checkpoint and fitted preparation artifacts.')
    task = run_info['dataset_id']
    c = get_dataset_config(task)
    f, station = select_frame(task, {'station':[str(payload.get('station') or '')], 'end':[str(payload.get('timestamp') or '')]})
    if not payload.get('timestamp'): raise ValueError('An explicit historical endpoint is required.')
    endpoint = pd.Timestamp(payload['timestamp'])
    if f.empty or f.timestamp.iloc[-1] != endpoint: raise ValueError('No observation at the requested endpoint.')
    history = f.tail(int(run_info['window_size'])+inference_context_rows(run_info)).copy()
    # Existing inference verifies raw order, continuity, saved feature schema and health.
    started = time.perf_counter()
    with INFERENCE_LOCK:
        result = replay_history(predictor(run_id),run_info['model_id'],history,task)
    result.update(execution_ms=(time.perf_counter()-started)*1000, actual=f.iloc[-1][c.target_column],
                  run_id=run_id, window_size=run_info['window_size'], horizon=run_info['prediction_horizon'],
                  input_source='historical raw dataset; saved training-fitted pipeline')
    return result


class Handler(BaseHTTPRequestHandler):
    server_version = 'SmartSoftLocal/1.0'

    def respond(self, value, status=200, content_type='application/json; charset=utf-8', filename=None):
        data = value if isinstance(value,bytes) else json.dumps(json_safe(value), ensure_ascii=False, allow_nan=False).encode() if content_type.startswith('application/json') else value
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cache-Control','no-cache')
        if filename: self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            q = parse_qs(parsed.query)
            if is_production() and path in {'/api/thermal/live','/api/thermal/control','/connectivity'}:
                return self.respond({'error':'Not found'},404)
            if path.startswith('/api/thermal/'):
                from thermal_monitoring import service as thermal
                if path == '/api/thermal/summary': return self.respond(thermal.summary())
                if path == '/api/thermal/replay': return self.respond(thermal.replay_payload(q.get('limit',[600])[0],q.get('fault',[None])[0],q.get('model',[None])[0]))
                if path == '/api/thermal/live': return self.respond(thermal.live_status())
                return self.respond({'error':'Unknown thermal endpoint.'},404)
            if path == '/api/health': return self.respond({'status':'ok','mode':'historical','version':'1.0.0'})
            if path == '/api/catalog': return self.respond(catalog())
            if path == '/api/model-info': return self.respond(model_information(q.get('model',['lstm'])[0]))
            if path == '/api/comparison': return self.respond(compare_runs(q))
            if path == '/api/explore': return self.respond(explore(q.get('dataset',['co'])[0],q))
            if path == '/api/quality':
                task = get_dataset_config(q.get('dataset',['co'])[0]).dataset_id
                return self.respond({'review':report(task,'data_quality_review/{task}_review.json'), 'features':report(task,'feature_engineering/{task}_features.json'), 'sequences':report(task,'time_series/{task}_sequences.json')})
            if path == '/api/quality-figure':
                task = get_dataset_config(q.get('dataset',['co'])[0]).dataset_id
                review = report(task,'data_quality_review/{task}_review.json')
                name = q.get('name',[''])[0]
                if not review or name not in review.get('figures',[]): raise ValueError('Unknown registered diagnostic figure.')
                base = (REPORTS/('co2' if task.startswith('co2') else 'data_quality_review')).resolve()
                figure = (base/name).resolve()
                if not figure.is_relative_to(base) or figure.suffix.lower() != '.png': raise ValueError('Invalid diagnostic figure.')
                return self.respond(figure.read_bytes(),content_type='image/png')
            if path == '/api/export':
                f,_ = select_frame(q.get('dataset',['co'])[0],q)
                return self.respond(f.to_csv(index=False).encode('utf-8-sig'),content_type='text/csv; charset=utf-8',filename='historical-observations.csv')
            if path.startswith('/api/runs/'):
                return self.respond(run_detail(path.split('/')[-1],q))
            if path.startswith('/api/artifact/'):
                _,_,_,run_id,key = path.split('/')
                run = find_run(run_id)
                artifact = run.read_artifact(key)
                # Checkpoints/joblib never leave the trusted backend through the UI.
                if artifact.suffix.lower() not in {'.json','.csv','.png','.gif','.html','.md'}: raise ValueError('Artifact type is not exposed.')
                return self.respond(artifact.read_bytes(),content_type=mimetypes.guess_type(artifact.name)[0] or 'application/octet-stream',filename=artifact.name)
            if path.startswith('/api/'): return self.respond({'error':'Unknown endpoint.'},404)
            target = (FRONTEND/path.lstrip('/')).resolve()
            if not target.is_relative_to(FRONTEND.resolve()): return self.respond({'error':'Invalid path.'},400)
            if not target.is_file(): target = FRONTEND/'index.html'
            if not target.is_file(): return self.respond({'error':'Build the frontend first, or use Vite on port 5173.'},404)
            return self.respond(target.read_bytes(),content_type=mimetypes.guess_type(target.name)[0] or 'application/octet-stream')
        except ConnectionError:
            # Navigation can cancel a cold historical-data request. The client
            # has gone away; do not attempt a second response or log a 500.
            return
        except (ValueError,KeyError,TypeError) as exc: self.respond({'error':str(exc)},400)
        except FileNotFoundError: self.respond({'error':'Required local source or artifact is unavailable.'},404)
        except Exception as exc:
            traceback.print_exc()
            self.respond({'error':f'Backend operation failed: {type(exc).__name__}. See the local server log.'},500)

    def do_POST(self):
        if is_production() and self.path == '/api/thermal/control':
            return self.respond({'error':'Not found'},404)
        origin = self.headers.get('Origin')
        allowed_origins={f'http://{host}:{port}' for host in ('127.0.0.1','localhost') for port in (self.server.server_port,5173)}
        if is_production():
            allowed_origins={v.rstrip('/') for v in (os.environ.get('SMARTSOFT_PUBLIC_URL',''),os.environ.get('RENDER_EXTERNAL_URL','')) if v}
        if origin and origin not in allowed_origins:
            return self.respond({'error':'This local service accepts same-origin research clients only.'},403)
        if self.path not in {'/api/inference','/api/thermal/control'}: return self.respond({'error':'Unknown endpoint.'},404)
        try:
            size = int(self.headers.get('Content-Length','0'))
            if not 0 < size <= 8192: raise ValueError('Invalid request size.')
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload,dict): raise ValueError('Expected a JSON object.')
            if self.path == '/api/thermal/control':
                from thermal_monitoring.service import control
                return self.respond(control(payload.get('action'),payload.get('model')))
            self.respond(infer(payload))
        except (ValueError,TypeError,KeyError) as exc: self.respond({'error':str(exc)},400)
        except Exception as exc:
            traceback.print_exc()
            self.respond({'error':f'Inference failed: {type(exc).__name__}. Check the local server log.'},500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=int(os.environ.get('PORT','10000' if is_production() else '8765')))
    parser.add_argument('--host',default='0.0.0.0' if is_production() else '127.0.0.1')
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host,args.port),Handler)
    print(f'Smart Sensors local API and built frontend: http://127.0.0.1:{args.port}',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()


if __name__ == '__main__': main()
