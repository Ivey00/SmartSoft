r"""Local SmartSoft frontend adapter. Never writes datasets or trains a model.

Run from the project root: .\.venv\Scripts\python.exe smart-soft-saas-backend\web_api.py
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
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

from utils.config import PROJECT_ROOT, get_dataset_config
from utils.data_loader import load_dataset
from utils.persistence import DEFAULT_RESULTS_ROOT, ExperimentRun, discover_runs, read_predictions

FRONTEND = PROJECT_ROOT / 'smart-soft-saas-frontend' / 'dist'
REPORTS = PROJECT_ROOT / 'datasets' / 'reports'
LABELS = {'co': 'CO', 'nox': 'NOx', 'so2': 'SO₂', 'o3': 'O₃'}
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
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def observations(task):
    config = get_dataset_config(task)
    frame = load_dataset(task)
    # A display copy only. Use the task's explicit missing marker policy.
    for name in (*config.feature_columns, config.target_column):
        frame[name] = frame[name].replace(list(config.missing_value_markers), np.nan)
    return frame.replace([np.inf, -np.inf], np.nan)


def runs():
    records = []
    for entry in discover_runs():
        run = ExperimentRun(DEFAULT_RESULTS_ROOT / entry['run_directory'])
        manifest = run.manifest
        smoke = bool((manifest.get('training_configuration') or {}).get('smoke'))
        metrics = json.loads(run.read_artifact('metrics').read_text(encoding='utf-8')) if 'metrics' in manifest['artifact_paths'] else {}
        records.append({**manifest, 'smoke': smoke, 'metrics': metrics,
                        'inference_available': manifest['status'] == 'COMPLETED' and not smoke and
                        manifest['model_id'] == 'lstm' and 'model_checkpoint' in manifest['artifact_paths']})
    return sorted(records, key=lambda r: r['created_at'], reverse=True)


def find_run(run_id):
    # Only discoverable local manifests; never accept a client-provided path.
    for entry in discover_runs():
        if entry['run_id'] == run_id:
            return ExperimentRun(DEFAULT_RESULTS_ROOT / entry['run_directory'])
    raise ValueError('Unknown saved experiment.')


def catalog():
    records = runs()
    tasks = []
    for task, label in LABELS.items():
        c = get_dataset_config(task)
        f = observations(task)
        station = str(f.station.iloc[0]) if 'station' in f else None
        single = f[f.station == station] if station else f
        latest = single.iloc[-1]
        valid = single.dropna(subset=[c.target_column])
        recent = single.tail(72)
        tasks.append(dict(id=task, label=label, source=c.source_name, target=c.target_column,
            unit=c.target_unit, rows=len(f), features=list(c.feature_columns),
            stations=sorted(f.station.unique().tolist()) if 'station' in f else [],
            start=f.timestamp.min(), end=f.timestamp.max(), station=station,
            latest=latest[c.target_column], latest_timestamp=latest.timestamp,
            last_valid_timestamp=valid.timestamp.iloc[-1] if len(valid) else None,
            missing_target_pct=float(f[c.target_column].isna().mean()*100),
            trend=recent[['timestamp', c.target_column]].rename(columns={c.target_column:'value'}).to_dict('records')))
    return dict(version='1.0.0', mode='historical', datasets=tasks, runs=records,
                models=[{'id': k, 'label': v, 'trained_tasks': sorted({r['dataset_id'] for r in records if r['model_id'] == k and not r['smoke']})} for k,v in MODEL_LABELS.items()],
                hardware={'status':'PENDING', 'devices':[], 'broker':None, 'topics':[]},
                python=platform.python_version(), source_count=2)


def select_frame(task, query):
    f = observations(task)
    station = query.get('station', [''])[0]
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


@lru_cache(maxsize=4)
def predictor(run_id):
    model_dir = DEFAULT_RESULTS_ROOT / 'LSTM'
    if str(model_dir) not in sys.path: sys.path.insert(0, str(model_dir))
    spec = importlib.util.spec_from_file_location('smartsoft_lstm_inference', model_dir/'inference.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LSTMPredictor(find_run(run_id).directory, device='cpu')


def infer(payload):
    run_id = payload.get('run_id')
    run_info = next((r for r in runs() if r['run_id'] == run_id), None)
    if not run_info or not run_info['inference_available']: raise ValueError('Select a completed full LSTM experiment with a checkpoint.')
    task = run_info['dataset_id']
    c = get_dataset_config(task)
    f, station = select_frame(task, {'station':[str(payload.get('station') or '')], 'end':[str(payload.get('timestamp') or '')]})
    if not payload.get('timestamp'): raise ValueError('An explicit historical endpoint is required.')
    endpoint = pd.Timestamp(payload['timestamp'])
    if f.empty or f.timestamp.iloc[-1] != endpoint: raise ValueError('No observation at the requested endpoint.')
    history = f.tail(int(run_info['window_size'])+3).copy()
    # Existing inference verifies raw order, continuity, saved feature schema and health.
    started = time.perf_counter()
    with INFERENCE_LOCK:
        result = predictor(run_id).predict_history(history)
    result.update(execution_ms=(time.perf_counter()-started)*1000, actual=f.iloc[-1][c.target_column],
                  run_id=run_id, window_size=run_info['window_size'], horizon=run_info['prediction_horizon'],
                  input_source='historical raw dataset; saved training-fitted pipeline')
    return result


class Handler(BaseHTTPRequestHandler):
    server_version = 'SmartSoftLocal/1.0'

    def respond(self, value, status=200, content_type='application/json; charset=utf-8', filename=None):
        data = json.dumps(json_safe(value), ensure_ascii=False, allow_nan=False).encode() if content_type.startswith('application/json') else value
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
            if path == '/api/health': return self.respond({'status':'ok','mode':'historical','version':'1.0.0'})
            if path == '/api/catalog': return self.respond(catalog())
            if path == '/api/explore': return self.respond(explore(q.get('dataset',['co'])[0],q))
            if path == '/api/quality':
                task = get_dataset_config(q.get('dataset',['co'])[0]).dataset_id
                return self.respond({'review':report(task,'data_quality_review/{task}_review.json'), 'features':report(task,'feature_engineering/{task}_features.json'), 'sequences':report(task,'time_series/{task}_sequences.json')})
            if path == '/api/quality-figure':
                task = get_dataset_config(q.get('dataset',['co'])[0]).dataset_id
                review = report(task,'data_quality_review/{task}_review.json')
                name = q.get('name',[''])[0]
                if not review or name not in review.get('figures',[]): raise ValueError('Unknown registered diagnostic figure.')
                base = (REPORTS/'data_quality_review').resolve()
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
        except (ValueError,KeyError,TypeError) as exc: self.respond({'error':str(exc)},400)
        except FileNotFoundError: self.respond({'error':'Required local source or artifact is unavailable.'},404)
        except Exception as exc:
            traceback.print_exc()
            self.respond({'error':f'Backend operation failed: {type(exc).__name__}. See the local server log.'},500)

    def do_POST(self):
        origin = self.headers.get('Origin')
        if origin and origin not in ('http://127.0.0.1:8765','http://localhost:8765','http://127.0.0.1:5173','http://localhost:5173'):
            return self.respond({'error':'This local service accepts same-origin research clients only.'},403)
        if self.path != '/api/inference': return self.respond({'error':'Unknown endpoint.'},404)
        try:
            size = int(self.headers.get('Content-Length','0'))
            if not 0 < size <= 8192: raise ValueError('Invalid request size.')
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload,dict): raise ValueError('Expected a JSON object.')
            self.respond(infer(payload))
        except (ValueError,TypeError,KeyError) as exc: self.respond({'error':str(exc)},400)
        except Exception as exc:
            traceback.print_exc()
            self.respond({'error':f'Inference failed: {type(exc).__name__}. Check the local server log.'},500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'Smart Sensors local API and built frontend: http://127.0.0.1:{args.port}',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()


if __name__ == '__main__': main()
