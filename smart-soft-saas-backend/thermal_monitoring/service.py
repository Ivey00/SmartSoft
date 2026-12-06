"""Thermal dashboard adapter: separate source labels and opt-in live worker."""
from functools import lru_cache
import json
from threading import Lock,Thread,Event
import time
import pandas as pd
from .pipeline import ARTIFACTS,load_data,FAULTS
from .runtime import replay
from app_environment import require_local_hardware, low_memory
from utils.fault_simulation import inject_fault

_LOCK=Lock();_STOP=Event();_THREAD=None
_LIVE={'status':'STOPPED','rows':[],'error':None,'data_source':'LIVE_HARDWARE'}


def summary():
    path=ARTIFACTS/'deployment.json'
    if not path.exists():return {'status':'UNAVAILABLE','reason':'Train and execute Thermal_Complete_Analysis.ipynb first.','data_source':'REAL_RECORDED_SESSION'}
    d=json.loads(path.read_text());f,m=load_data()
    return {'status':'READY','recommended':d['recommended'],'models':[
        {'id':family,'test':v['test']['metrics'],'validation_rmse':d['validation_rmse'][family],
         'training_seconds':d['training_seconds'][family],'latency_ms':d['inference_latency_ms'][family]} for family,v in d['metrics'].items()],
        'baseline':d['baseline']['test']['metrics'],'source_session':m['session_id'],'rows':len(f),
        'start':f.timestamp.iloc[0].isoformat(),'end':f.timestamp.iloc[-1].isoformat(),
        'valid_targets':int(f.temperature_c.notna().sum()),'feature_names':m['roles']['candidate_inputs'],
        'feature_history_seconds':d['feature_history']*2,'sequence_observations':d['sequence_observations'],
        'limitations':d['limitations'],'placement':m.get('sensor_placement'),'fault_types':list(FAULTS),
        'unit':'C','data_source':'REAL_RECORDED_SESSION'}


@lru_cache(maxsize=12)
def _cached_replay(limit,fault,model_version,model):
    f,_=load_data();f=f.tail(limit).copy()
    mask=pd.Series(False,index=f.index)
    if fault:
        f=f.reset_index(drop=True);f['partition']='test'
        start=min(len(f)-30,max(100,len(f)//2))
        injected=inject_fault(f,column='temperature_c',fault_type=fault,start=f.timestamp.iloc[start],
            duration_seconds=120,magnitude=8,partition='test',allow_test_partition=True)
        f=injected.modified;mask=injected.fault_mask
        if fault in ('missing','disconnection'):
            f.loc[mask,'sensor_status']='DISCONNECTED' if fault=='disconnection' else 'MISSING'
            if fault=='disconnection':f.loc[mask,'mqtt_connected']=False
            f.loc[mask,'humidity_pct']=float('nan')
    records=replay(f,model=model)
    for i,row in enumerate(records):row.update(simulated_fault=bool(fault),synthetic_fault_active=bool(mask.iloc[i]),scenario=fault or 'recorded')
    return {'rows':records,'data_source':'OFFLINE_REPLAY','simulated_fault':bool(fault),'scenario':fault,
            'note':'Historical timestamps; never live telemetry. Fault scenarios alter a copy only.'}


def replay_payload(limit=600,fault=None,model=None):
    limit=int(limit)
    if not 100<=limit<=1200:raise ValueError('Replay limit must be 100..1200')
    if fault and fault not in FAULTS:raise ValueError('Unknown fault scenario')
    path=ARTIFACTS/'deployment.json'
    if not path.exists():raise ValueError('Thermal model unavailable; execute the notebook first')
    deployment=json.loads(path.read_text())
    model=model or deployment['recommended']
    if model not in deployment['runs']:raise ValueError('Unknown thermal model')
    replay_fn=_cached_replay.__wrapped__ if low_memory() else _cached_replay
    return replay_fn(limit,fault,path.stat().st_mtime_ns,model)


def live_status():
    require_local_hardware()
    with _LOCK:return _LIVE|{'rows':list(_LIVE['rows'])}


def control(action,model=None):
    require_local_hardware()
    global _THREAD
    if action=='stop':
        _STOP.set()
        return live_status()
    if action!='start':raise ValueError('Thermal live action must be start or stop')
    if not (ARTIFACTS/'deployment.json').exists():raise ValueError('Thermal models unavailable')
    deployment=json.loads((ARTIFACTS/'deployment.json').read_text())
    model=model or deployment['recommended']
    if model not in deployment['runs']:raise ValueError('Unknown thermal model')
    def consume(row):
        with _LOCK:
            _LIVE['rows'].append(row);_LIVE['rows']=_LIVE['rows'][-900:]
    def worker():
        try:live_loop(duration_seconds=3600,callback=consume,stop_event=_STOP,model=model)
        except Exception as exc:
            with _LOCK:_LIVE.update(status='ERROR',error=f'{type(exc).__name__}: {exc}')
        finally:
            with _LOCK:
                if _LIVE['status']!='ERROR':_LIVE['status']='STOPPED'
    with _LOCK:
        if _THREAD and _THREAD.is_alive():
            if _LIVE.get('active_model') != model:raise ValueError('Stop live inference before changing its model')
            return _LIVE|{'rows':list(_LIVE['rows'])}
        _STOP.clear();_LIVE.update(status='RUNNING',rows=[],error=None,active_model=model)
        _THREAD=Thread(target=worker,name='thermal-live-inference',daemon=True);_THREAD.start()
    return live_status()


def live_loop(**kwargs):
    """Lazy local-only transport import; no hardware initialization in production."""
    require_local_hardware()
    from .runtime import live_loop as run
    return run(**kwargs)
