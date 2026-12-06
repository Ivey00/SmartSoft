"""Thermal-specific leakage, seconds-based reuse and runtime policy checks."""
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from utils.supervision import SupervisionConfig,SensorSupervisor,evaluate_fault_events
from utils.fault_simulation import inject_fault
from utils.time_series import IndexedSequenceDataset
from thermal_monitoring.pipeline import CANDIDATE_FEATURES,engineer_frame,prepare,load_data,ARTIFACTS,load_bundle,infer_bundle
from thermal_monitoring.runtime import ThermalRuntime,replay


def example(n=250):
    x=np.arange(n)
    f=pd.DataFrame({'timestamp':pd.date_range('2026-12-05',periods=n,freq='2s',tz='UTC')})
    for j,c in enumerate(CANDIDATE_FEATURES):f[c]=np.sin(x/(20+j))+j+.001*x
    f['temperature_c']=35+np.sin(x/50);f['humidity_pct']=30.;f['sensor_status']='VALID';f['mqtt_connected']=True;f['hardware_status']='VALID'
    return f


def test_causal_features_exclude_target_humidity_flags_and_future():
    f=example();a,names=engineer_frame(f,15)
    changed=f.copy();changed['temperature_c']=999.;changed['humidity_pct']=-200;changed['sensor_status']='INVALID';changed.loc[160:,CANDIDATE_FEATURES]=900
    b,names2=engineer_frame(changed,15)
    assert names==names2 and len(names)==70
    pd.testing.assert_frame_equal(a[names].iloc[:160],b[names].iloc[:160])
    assert all(any(name.startswith(c) for c in CANDIDATE_FEATURES) for name in names)


def test_real_timestamps_jitter_allowed_gaps_rejected():
    f=example();f['timestamp']+=pd.to_timedelta(np.arange(len(f))*.001,unit='s');f.loc[120:,'timestamp']+=pd.Timedelta(seconds=8)
    a,names=engineer_frame(f,15)
    seq=IndexedSequenceDataset(a,names,'temperature_c',dataset_id='thermal',window_size=15,sampling_frequency='2s')
    assert len(seq)>0
    assert not any(start<120<=end for start,end in zip(seq.valid_start_indices,seq.valid_end_indices))
    assert a[names].iloc[120:135].isna().any(axis=1).all()


def test_missing_targets_never_required_for_inference_windows():
    f=example();f['temperature_c']=np.nan
    seq=IndexedSequenceDataset(f,CANDIDATE_FEATURES,'temperature_c',dataset_id='thermal',window_size=15,sampling_frequency='2s',require_target=False)
    supervised=IndexedSequenceDataset(f,CANDIDATE_FEATURES,'temperature_c',dataset_id='thermal',window_size=15,sampling_frequency='2s')
    assert len(seq)==len(f)-14 and len(supervised)==0
    assert np.isnan(seq.target_array).all() # No fabricated zero labels.


def test_training_only_fit_and_nonoverlapping_partitions():
    f=example(1800);p=prepare(f)
    changed=f.copy();changed.loc[1530:,CANDIDATE_FEATURES]=99999.;changed.loc[1530:,'temperature_c']=-999
    q=prepare(changed)
    np.testing.assert_allclose(p['scaler'].mean_,q['scaler'].mean_)
    np.testing.assert_allclose(p['target_scaler'].mean_,q['target_scaler'].mean_)
    assert p['history']==q['history']
    for a,b in [('train','validation'),('validation','test')]:
        assert p['batches'][a].target_timestamps.max()<p['batches'][b].target_timestamps.min()
    assert len(set(t['validation_rows'] for t in p['selection']))==1


@pytest.mark.parametrize('fault',['spike','offset','drift','frozen','missing','disconnection'])
def test_six_existing_fault_semantics_seconds_and_copy(fault):
    f=example(700);f['partition']='test';original=f.copy(deep=True)
    r=inject_fault(f,column='temperature_c',fault_type=fault,start=f.timestamp.iloc[100],duration_seconds=600,magnitude=8,partition='test',allow_test_partition=True)
    pd.testing.assert_frame_equal(f,original)
    assert r.event['fault_type']==fault and r.event['duration_seconds']==600
    assert r.fault_mask.sum()==(1 if fault=='spike' else 300)
    if fault=='disconnection':assert not r.measurement_received[r.fault_mask].any()
    if fault=='missing':assert r.measurement_received.all() and r.modified.temperature_c[r.fault_mask].isna().all()


def test_supervision_preserves_two_second_history_and_event_units():
    c=SupervisionConfig(frozen_observations=4,warmup_observations=1,persistence_observations=1,sampling_seconds=2,sampling_tolerance_seconds=1)
    s=SensorSupervisor(c)
    for t in pd.date_range('2026',periods=5,freq='2s'):
        r=s.update(timestamp=t,measured_value=40,predicted_value=40,inputs_available=True)
    assert r['alarm'] and 'possible_frozen_measurement' in r['fault_type']
    times=pd.date_range('2026',periods=8,freq='2s');truth=np.array([0,0,1,1,1,0,0,0],bool);alarms=np.array([0,0,0,1,1,0,0,0],bool)
    e=evaluate_fault_events(times,truth,alarms,sampling_seconds=2,sampling_tolerance_seconds=1)
    assert e['true_positive_events']==1 and e['detection_delays_hours']==[2/3600]
    assert e['recovery_delays_hours']==[0]


def runtime_stub():
    config=SupervisionConfig(residual_threshold=2,warmup_observations=1,persistence_observations=2,recovery_observations=3,sampling_seconds=2,sampling_tolerance_seconds=1)
    return ThermalRuntime(bundle={'preparation':{'history':15},'family':'test_stub'},deployment={'supervision':asdict(config)})


def test_dropout_replacement_recovery_and_unavailable_hardware():
    runtime=runtime_stub();rows=example(8).to_dict('records')
    rows[0].update(sensor_status='DISCONNECTED',temperature_c=None,mqtt_connected=False)
    r=runtime.update(rows[0],prediction_override=35)
    assert r['operating_mode']=='estimated' and r['output_temperature_c']==35
    for row in rows[1:4]:r=runtime.update(row,prediction_override=float(row['temperature_c']))
    assert r['operating_mode']=='physical'
    row=rows[4]|{'cpu_package_power_w':np.nan,'sensor_status':'DISCONNECTED','temperature_c':None,'mqtt_connected':False}
    r=runtime.update(row,prediction_override=35)
    assert r['operating_mode']=='unavailable' and r['estimated_temperature_c'] is None


@pytest.mark.skipif(not (ARTIFACTS/'deployment.json').exists(),reason='Execute actual training notebook first')
def test_actual_four_models_reloading_and_offline_dropout():
    d=json.loads((ARTIFACTS/'deployment.json').read_text())
    assert set(d['runs'])=={'linear','mlp','cnn','lstm'}
    for family,path in d['runs'].items():
        b=load_bundle(path);x=np.zeros((1,15,len(b['preparation']['feature_names'])),dtype='float32')
        assert np.isfinite(infer_bundle(b,x)).all()
        assert b['run'].manifest['status']=='COMPLETED'
    f,_=load_data();records=pd.DataFrame(replay(f.tail(180),dropout=True))
    assert records.physical_temperature_c.isna().all() and records.estimated_temperature_c.notna().any()
    assert records.data_source.eq('OFFLINE_REPLAY').all()

def test_atomic_manifest_windows_retry_is_bounded(tmp_path,monkeypatch):
    import utils.persistence as persistence
    run=persistence.create_experiment('linear','thermal',root=tmp_path)
    original=persistence.os.replace;attempts=[]
    def transient(source,destination):
        attempts.append(1)
        if len(attempts)<3:raise PermissionError('temporary scanner lock')
        return original(source,destination)
    monkeypatch.setattr(persistence.os,'replace',transient)
    run.set_status('RUNNING')
    assert len(attempts)==3 and json.loads((run.directory/'manifest.json').read_text())['status']=='RUNNING'


def test_thermal_defaults_are_not_hourly():
    from utils.config import get_benchmark_config,get_feature_config
    assert get_benchmark_config('thermal').sampling_frequency=='2s'
    assert get_benchmark_config('co').sampling_frequency=='1h'
    assert not get_feature_config('thermal').hour


@pytest.mark.skipif(not (ARTIFACTS/'deployment.json').exists(),reason='Requires actual trained thermal artifacts')
def test_thermal_http_api_and_existing_gas_routes():
    from http.server import ThreadingHTTPServer
    from threading import Thread
    from urllib.request import urlopen,Request
    from urllib.error import HTTPError
    import web_api
    server=ThreadingHTTPServer(('127.0.0.1',0),web_api.Handler)
    thread=Thread(target=server.serve_forever,daemon=True);thread.start();base=f'http://127.0.0.1:{server.server_port}'
    try:
        summary=json.load(urlopen(base+'/api/thermal/summary',timeout=60));assert summary['status']=='READY' and len(summary['models'])==4
        replayed=json.load(urlopen(base+'/api/thermal/replay?limit=200&fault=disconnection',timeout=60))
        assert replayed['data_source']=='OFFLINE_REPLAY' and replayed['simulated_fault']
        linear=json.load(urlopen(base+'/api/thermal/replay?limit=180&model=linear',timeout=60))
        assert all(row['active_model']=='linear' for row in linear['rows'])
        assert any(r['operating_mode']=='estimated' and r['physical_temperature_c'] is None for r in replayed['rows'])
        health=json.load(urlopen(base+'/api/health',timeout=10));assert health['status']=='ok'
        exploration=json.load(urlopen(base+'/api/explore?dataset=co&limit=2',timeout=60));assert exploration
        with pytest.raises(HTTPError) as exc:urlopen(base+'/api/thermal/replay?limit=1',timeout=10)
        assert exc.value.code==400
    finally:server.shutdown();server.server_close();thread.join()


def test_live_model_load_failure_is_reported(monkeypatch):
    from thermal_monitoring import service
    def fail(**kwargs):raise FileNotFoundError('test missing model checkpoint')
    monkeypatch.setattr(service,'live_loop',fail)
    if not (ARTIFACTS/'deployment.json').exists():pytest.skip('Actual deployment not yet created')
    service.control('start');service._THREAD.join(timeout=5)
    state=service.live_status()
    assert state['status']=='ERROR' and 'missing model checkpoint' in state['error'] and not state['rows']

@pytest.mark.skipif(not (ARTIFACTS/'deployment.json').exists(),reason='Requires actual trained thermal artifacts')
def test_live_watchdog_continues_without_any_mqtt_messages(monkeypatch):
    from thermal_monitoring import runtime as rt
    f,_=load_data();f=f.tail(100).reset_index(drop=True)
    clock=[0.];position=[0]
    class Hardware:
        def sample(self):
            row=f.iloc[min(position[0],len(f)-1)];position[0]+=1
            return {'values':row[CANDIDATE_FEATURES].to_dict(),'status':'VALID'}
        def close(self):pass
    class Subscriber:
        connected=False;subscribed=False
        def start(self):pass
        def select(self,cutoff):return {},'DISCONNECTED',None
        def close(self):pass
    monkeypatch.setattr('thermal_monitoring.hardware_client.HardwareClient',lambda config:Hardware())
    monkeypatch.setattr('thermal_monitoring.mqtt_client.SensorSubscriber',lambda config:Subscriber())
    monkeypatch.setattr(rt.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(rt.time,'sleep',lambda seconds:clock.__setitem__(0,clock[0]+seconds))
    monkeypatch.setattr('thermal_monitoring.data_validator.utc_now',lambda:(pd.Timestamp('2026-12-05T00:00:00Z')+pd.Timedelta(seconds=clock[0])).isoformat())
    records=rt.live_loop(160)
    assert len(records)==80
    assert any(r['estimated_temperature_c'] is not None for r in records)
    assert all(not r['mqtt_connected'] and r['physical_temperature_c'] is None for r in records)
    assert all(r['operating_mode']=='estimated' for r in records if r['estimated_temperature_c'] is not None)

def test_registered_thermal_loader_preserves_complete_acquisition_schema():
    from utils.data_loader import load_dataset
    from thermal_monitoring.pipeline import SOURCE
    shared=load_dataset('thermal')
    original=pd.read_csv(SOURCE,parse_dates=['timestamp','mqtt_received_at','hardware_started_at','hardware_sampled_at'])
    pd.testing.assert_frame_equal(shared,original)
    assert len(shared)==10796 and shared.sensor_status.eq('VALID').sum()==10731

def test_manual_model_choice_uses_own_validation_calibration_and_preserves_recommendation():
    from thermal_monitoring import service
    before=(ARTIFACTS/'deployment.json').read_bytes()
    selected=ThermalRuntime(model='linear')
    assert selected.bundle['family']=='linear'
    records=service.replay_payload(180,model='linear')['rows']
    assert records and all(r['active_model']=='linear' for r in records)
    assert any(r['estimated_temperature_c'] is not None for r in records)
    prediction=pd.read_csv(selected.bundle['run'].read_artifact('thermal_predictions'))
    v=prediction[prediction.partition.eq('validation')]
    expected=max(2.,float(np.quantile(np.abs(v.actual-v.predicted),.995)))
    assert selected.supervisor.config.residual_threshold==pytest.approx(expected)
    assert (ARTIFACTS/'deployment.json').read_bytes()==before
    with pytest.raises(ValueError,match='Unknown thermal model'):service.replay_payload(180,model='unknown')


def test_running_live_model_cannot_change_until_stopped(monkeypatch):
    from thermal_monitoring import service
    calls=[]
    def worker(**kwargs):
        calls.append(kwargs['model']);kwargs['stop_event'].wait(5)
    monkeypatch.setattr(service,'live_loop',worker)
    try:
        state=service.control('start','linear')
        assert state['active_model']=='linear'
        with pytest.raises(ValueError,match='Stop live inference'):service.control('start','cnn')
    finally:
        service.control('stop');service._THREAD.join(timeout=6)
    assert calls==['linear']
