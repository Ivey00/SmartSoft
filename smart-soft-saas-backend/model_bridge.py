"""Read-only transport adapters for the team's four existing model interfaces.

Family modules use short imports such as ``from model import GasCNN``. Load
them under distinct module identities and restore short aliases immediately,
so selecting a different family cannot reuse another family's ``model.py``.
Call loading/replay under the API inference lock. No training or fitting occurs.
"""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

import numpy as np

from utils.config import PROJECT_ROOT, get_dataset_config
from utils.persistence import DEFAULT_RESULTS_ROOT, MODEL_DIRECTORIES

CLASSES = {'linear':'LinearSensor','cnn':'CNNInference','lstm':'LSTMPredictor','mlp':'MLPInference'}
MODEL_CODE_ROOT=PROJECT_ROOT/'smart-soft-saas-backend/smart-sensors-models'
PREPARATION_KEYS = ('preprocessing_feature_schema','preprocessing_metadata',
                    'preprocessing_preparation','preprocessing_scaler')


def inference_context_rows(manifest):
    config=manifest.get('feature_configuration') or {}
    return max([3,*(config.get('lags',[]) if config.get('lag_features') else []),
                *(config.get('rolling_windows',[]) if config.get('rolling_statistics') else [])])


def implementation_info(model_id):
    folder = MODEL_CODE_ROOT / MODEL_DIRECTORIES[model_id]
    return {
        'implementation_available': (folder/'inference.py').is_file(),
        'directory': folder.relative_to(PROJECT_ROOT).as_posix(),
        'inference_class': CLASSES[model_id],
        'input_layout': {'linear':'(batch, window × features)', 'cnn':'(batch, features, window)',
                         'lstm':'(batch, window, features)', 'mlp':'(batch, window × features)'}[model_id],
        'training_history_supported': model_id != 'linear',
    }


def inference_readiness(run):
    m = run.manifest
    if m['model_id'] not in CLASSES: return False, 'Unsupported model family.'
    if m['status'] != 'COMPLETED': return False, 'Experiment has not completed.'
    if m.get('synthetic_demo'): return False, 'Synthetic experiments are excluded.'
    if (m.get('training_configuration') or {}).get('smoke'): return False, 'Smoke experiments are excluded.'
    if not implementation_info(m['model_id'])['implementation_available']:
        return False, 'The model inference implementation is missing.'
    try:
        for key in ('model_checkpoint', *PREPARATION_KEYS): run.read_artifact(key)
    except (ValueError, FileNotFoundError, OSError) as exc:
        return False, f'Required trusted checkpoint/preparation artifact unavailable: {exc}'
    return True, None


def _load_file(name, path):
    if name in sys.modules: return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None: raise ImportError(f'Cannot load model interface {name}.')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try: spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


@lru_cache(maxsize=4)
def family_module(model_id):
    if model_id not in CLASSES: raise ValueError('Unsupported model family.')
    directory = MODEL_CODE_ROOT / MODEL_DIRECTORIES[model_id]
    absent = object()
    saved = {key:sys.modules.get(key,absent) for key in ('model','config')}
    try:
        for short in ('model','config'):
            file = directory/f'{short}.py'
            if file.is_file(): sys.modules[short] = _load_file(f'_smartsoft_{model_id}_{short}',file)
            else: sys.modules.pop(short,None)
        return _load_file(f'_smartsoft_{model_id}_inference',directory/'inference.py')
    finally:
        for key,value in saved.items():
            if value is absent: sys.modules.pop(key,None)
            else: sys.modules[key] = value


def create_predictor(run):
    model_id = run.manifest['model_id']
    module = family_module(model_id)
    factory = getattr(module, CLASSES[model_id])
    if model_id == 'lstm': return factory(run.directory,device='cpu')
    if model_id == 'mlp': return factory(run.directory,allow_fallback=False)
    return factory(run.directory)


def replay_history(engine, model_id, history, dataset_id):
    """Return a common estimate contract while retaining the native response.

    An MLP diagnostic estimate is distinct from its supervised output_value.
    Never substitute a measured target or fallback output for the estimate.
    """
    c = get_dataset_config(dataset_id)
    if model_id == 'lstm':
        native = engine.predict_history(history)
        estimate = native.get('estimated_concentration')
        reason = native.get('input_validation_status')
    elif model_id == 'linear':
        native = engine.predict_latest(history)
        estimate = native.get('predicted')
        reason = native.get('reason')
    else:
        engine.reset()
        native = {}
        for row in history.to_dict('records'):
            packet = {'timestamp':row['timestamp'], 'measurements':{name:row[name] for name in c.feature_columns}}
            if c.station_column: packet['station'] = row['station']
            # No target value or externally confirmed fault is supplied.
            native = engine.update(**packet)
        estimate = native.get('prediction') if model_id == 'cnn' else native.get('estimated_value')
        reason = native.get('status') if model_id == 'cnn' else native.get('sensor_status')
    available = bool(native.get('prediction_available',estimate is not None) and
                     estimate is not None and np.isfinite(estimate))
    return {
        'model_id':model_id, 'dataset_id':dataset_id,
        'timestamp':history.timestamp.iloc[-1].isoformat(),
        'station':str(history.station.iloc[-1]) if c.station_column else None,
        'target_unit':c.target_unit, 'prediction_available':available,
        'estimated_concentration':float(estimate) if available else None,
        'input_validation_status':'VALID' if available else 'UNAVAILABLE',
        'reason':reason, 'estimate_nonnegative':bool(estimate >= 0) if available else None,
        'diagnostic_only':True, 'fallback_enabled':False, 'native_response':native,
        'limitations':(['SO₂ MLP is diagnostic-only; fallback remains disabled.']
                       if model_id == 'mlp' and dataset_id == 'so2' else [])
                       + (['Negative estimate retained as model output; not a valid physical replacement.']
                          if available and estimate < 0 else []),
    }
