import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import requests
from thermal_monitoring.configuration import load_config
from thermal_monitoring.data_validator import number, parse_payload, utc_now
from thermal_monitoring.hardware_client import HardwareClient
from thermal_monitoring.mqtt_client import SensorSubscriber
from thermal_monitoring.sensor_mapping import FEATURES, discover, build_mapping, extract
from thermal_monitoring.storage import CANDIDATE_FEATURES, FIELDS, SessionStorage, read_events, restore_hardware
from thermal_monitoring.data_collector import Collector


@pytest.fixture
def config(tmp_path):
    return load_config() | {'output_directory': tmp_path, 'duration_seconds': 6, 'interval_seconds': 2, 'mqtt_phase_alignment':False}


def payload(uptime=1000, **values):
    return json.dumps({'sensor':'DHT11','temperature':31.3,'humidity':40,'uptime_ms':uptime} | values).encode()


def leaf(name, sid, kind, value):
    return {'Text':name,'SensorId':sid,'Type':kind,'Value':value}


@pytest.mark.parametrize('value', [None,True,False,'NaN','inf',float('nan'),float('inf'),'abc',[],{}])
def test_nonfinite_or_nonnumeric(value):
    assert number(value) is None


def test_numeric_units_and_zero():
    assert number(' 12,3 W',unit=True)==12.3
    assert number(0,0,100)==0
    assert number('1.0e2 W',unit=True) is None


@pytest.mark.parametrize('raw',[b'no json',b'[]',b'null',b'\xff',b'x'*4097])
def test_bad_json(raw,config):
    assert parse_payload(raw,config)['errors']


@pytest.mark.parametrize('field,value', [('temperature',-1),('temperature',51),('temperature','NaN'),
                                      ('humidity',101),('humidity',None),('uptime_ms',-1),
                                      ('uptime_ms',1.5),('sensor','other')])
def test_invalid_payload(field,value,config):
    result=parse_payload(payload(**{field:value}),config)
    assert result['errors']
    if field=='temperature':
        assert result['temperature_c'] is None
        assert result['raw_temperature']==json.dumps(value)


def test_valid_numeric_strings(config):
    result=parse_payload(payload(temperature='31.3',humidity='40',uptime_ms='1234'),config)
    assert not result['errors']
    assert result['temperature_c']==31.3 and result['uptime_ms']==1234


def test_context_mapping_excludes_memory_and_bus():
    tree={'Text':'PC','Children':[
        leaf('CPU Total','/intelcpu/0/load/0','Load','20 %'),
        leaf('Core Average','/intelcpu/0/temperature/1','Temperature','55 C'),
        leaf('CPU Memory','/intelcpu/0/power/3','Power','0 W'),
        leaf('CPU Package','/intelcpu/0/power/0','Power','10 W'),
        leaf('Bus Speed','/intelcpu/0/clock/0','Clock','100 MHz'),
        leaf('P-Core #1','/intelcpu/0/clock/1','Clock','2000 MHz'),
        leaf('P-Core #2','/intelcpu/0/clock/2','Clock','3000 MHz'),
        leaf('Memory','/vram/load/1','Load','80 %'),
        leaf('Memory','/ram/load/0','Load','45 %')]}
    sensors=discover(tree)
    mapping=build_mapping(sensors)
    values,sources,issues=extract(sensors,mapping)
    assert len(sensors)==9 and sensors[0]['path']=='/PC/CPU Total'
    assert values['cpu_frequency_mhz']==2500
    assert values['ram_usage_pct']==45
    assert values['cpu_temperature_c']==55
    assert values['gpu_temperature_c'] is None and values['fan_speed_rpm'] is None
    assert next(s for s in sensors if s['name']=='CPU Memory')['excluded']
    assert all('/intelcpu/0/power/3' not in spec['sensor_ids'] for spec in mapping.values())


def test_ambiguous_gpu_is_missing():
    sensors=discover({'Children':[leaf('GPU Core',f'/gpu/{i}/load/0','Load','5 %') for i in range(2)]})
    spec=build_mapping(sensors)['gpu_usage_pct']
    assert spec['ambiguous'] and not spec['sensor_ids']


@pytest.mark.parametrize('tree',[[],{'Children':{}},{'Children':[1]}])
def test_bad_hardware_tree(tree):
    with pytest.raises(ValueError):discover(tree)


def connected_subscriber(config,clock):
    subscriber=SensorSubscriber(config,monotonic=clock)
    subscriber.connected=subscriber.subscribed=True
    return subscriber


def test_stale_duplicate_retained_restart_and_cutoff(config):
    now=[10.0]
    s=connected_subscriber(config,lambda:now[0])
    s.ingest(payload())
    assert s.select(9)[1]=='MISSING'  # Future reception is ineligible.
    event,status,age=s.select(11)
    assert status=='VALID' and age==1000
    assert s.select(12)[1]=='DUPLICATE'
    now[0]=12
    s.ingest(payload())
    assert s.select(12)[1]=='DUPLICATE'
    assert s.select(18)[1]=='STALE'
    now[0]=19
    s.ingest(payload(100))
    event,status,_=s.select(19)
    assert status=='VALID' and event['restart'] and s.restarts==1
    now[0]=20
    s.ingest(payload(200),retained=True)
    assert s.select(20)[1]=='STALE'
    s.connected=False
    assert s.select(20)[1]=='STALE'  # Staleness independent of connection flag.


def test_missing_invalid_disconnect(config):
    s=connected_subscriber(config,lambda:1)
    assert s.select(1)[1]=='MISSING'
    s.ingest(payload(temperature=None))
    assert s.select(1)[1]=='MISSING'
    s.ingest(b'bad')
    assert s.select(1)[1]=='INVALID'
    s.connected=False
    assert s.select(1)[1]=='DISCONNECTED'


def test_auxiliary_humidity_never_blocks_valid_temperature(config):
    s=connected_subscriber(config,lambda:1)
    s.ingest(payload(humidity=19))
    event,status,_=s.select(1)
    assert status=='VALID' and event['temperature_c']==31.3
    assert event['humidity_pct'] is None and 'HUMIDITY_INVALID' in event['errors']


def test_malformed_bytes_preserved_and_journal_keeps_between_tick_events(config):
    import base64
    storage=SessionStorage(config['output_directory'],'journal')
    s=connected_subscriber(config,lambda:1)
    s.event_sink=storage.append_event
    s.ingest(b'\xffbroken')
    s.ingest(payload())
    event,status,_=s.select(1)
    assert status=='VALID'  # Earlier malformed observation remains in the audit journal.
    storage.close()
    events=list(read_events(storage.mqtt_path))
    assert len(events)==2
    assert base64.b64decode(events[0]['raw_payload_base64'])==b'\xffbroken'
    assert events[0]['errors']


def test_hardware_native_nan_preserved_as_flagged_raw_text():
    sensors=discover(leaf('CPU Total','/intelcpu/0/load/0','Load',float('nan')))
    values,_,issues=extract(sensors,build_mapping(sensors))
    assert values['cpu_usage_pct'] is None and issues['cpu_usage_pct']
    assert sensors[0]['raw_value']=='nan'
    json.dumps(sensors,allow_nan=False)


def test_paho_v2_connect_subscribe_and_outage(config):
    s=SensorSubscriber(config)
    client=Mock()
    success=SimpleNamespace(is_failure=False)
    s.on_connect(client,None,None,success,None)
    client.subscribe.assert_called_once_with(config['mqtt_topic'],qos=1)
    assert s.connected and not s.subscribed
    s.on_subscribe(client,None,1,[success],None)
    assert s.subscribed
    s.on_disconnect(client,None,None,success,None)
    assert not s.connected and not s.subscribed and s.interruptions==1


def test_csv_exclusive_incremental_and_missing(tmp_path):
    storage=SessionStorage(tmp_path,'session')
    storage.append({'timestamp':'2026-01-01T00:00:00Z','temperature_c':None,'raw_humidity':'NaN'})
    with storage.path.open(newline='',encoding='utf-8') as f:
        row=next(csv.DictReader(f))
    assert row['temperature_c']=='' and row['raw_humidity']=='NaN'
    with pytest.raises(FileExistsError):SessionStorage(tmp_path,'session')
    storage.close()


def test_http_outage_keeps_only_real_fallbacks(config,monkeypatch):
    client=HardwareClient(config)
    client.connected=True
    client.session.get=Mock(side_effect=requests.ConnectionError('offline'))
    monkeypatch.setattr('thermal_monitoring.hardware_client.psutil.cpu_percent',lambda _:23)
    monkeypatch.setattr('thermal_monitoring.hardware_client.psutil.virtual_memory',lambda:SimpleNamespace(percent=42))
    monkeypatch.setattr('thermal_monitoring.hardware_client.psutil.cpu_freq',lambda:None)
    sample=client.sample()
    assert sample['status']=='DISCONNECTED' and client.interruptions==1
    assert sample['values']['cpu_usage_pct']==23 and sample['values']['ram_usage_pct']==42
    assert sample['values']['cpu_frequency_mhz'] is None
    assert sample['values']['cpu_temperature_c'] is None
    assert sample['sources']['cpu_usage_pct']=='psutil.cpu_percent'
    client.close()


class Clock:
    def __init__(self):self.now=0
    def __call__(self):return self.now
    def sleep(self,seconds):self.now+=seconds


class FakeHardware:
    mapping=build_mapping([])
    discovered=[]
    http_failures=1
    interruptions=0
    def __init__(self,callback=None):self.callback=callback;self.closed=False
    def sample(self):
        if self.callback:self.callback()
        return {'values':dict.fromkeys(FEATURES),'sources':dict.fromkeys(FEATURES),'issues':{},'raw':[],
                'sampled_at':utc_now(),'started_at':utc_now(),'status':'DISCONNECTED','error':'offline'}
    def close(self):self.closed=True


@pytest.mark.parametrize('mode',['complete','stop','interrupt','failure'])
def test_collection_termination_and_cleanup(mode,config):
    clock=Clock()
    subscriber=SensorSubscriber(config,monotonic=clock)
    subscriber.start=Mock()
    subscriber.close=Mock()
    hardware=FakeHardware()
    collector=Collector(config,hardware,subscriber,clock,clock.sleep,Mock())
    if mode=='stop':hardware.callback=collector.stop
    if mode=='interrupt':hardware.callback=Mock(side_effect=KeyboardInterrupt)
    if mode=='failure':hardware.callback=Mock(side_effect=RuntimeError('test failure'))
    result=collector.run()
    assert result['completion_status']=={'complete':'COMPLETE','stop':'INTERRUPTED','interrupt':'INTERRUPTED','failure':'FAILED'}[mode]
    assert hardware.closed
    subscriber.close.assert_called_once()
    if mode=='complete':
        assert result['total_rows']==3 and clock.now==6
        assert result['valid_target_measurements']==0 and result['status_counts']['DISCONNECTED']==3
    assert len(list(config['output_directory'].glob('*.metadata.json')))==1
    assert len(list(config['output_directory'].glob('*.quality.json')))==1


def test_no_catchup_rows_after_slow_http(config):
    clock=Clock()
    subscriber=SensorSubscriber(config,monotonic=clock)
    subscriber.start=Mock();subscriber.close=Mock()
    result=Collector(config,FakeHardware(lambda:clock.sleep(3)),subscriber,clock,clock.sleep,Mock()).run()
    assert result['total_rows']==1 and result['skipped_ticks']==1 and result['deadline_overruns']==1


def test_valid_labels_survive_http_outage_and_invalid_auxiliary(config,monkeypatch):
    from datetime import datetime,timezone
    clock=Clock()
    def timestamp():
        return datetime.fromtimestamp(1800000000+clock(),timezone.utc).isoformat(timespec='milliseconds').replace('+00:00','Z')
    monkeypatch.setattr('thermal_monitoring.data_collector.utc_now',timestamp)
    monkeypatch.setattr('thermal_monitoring.mqtt_client.utc_now',timestamp)
    subscriber=connected_subscriber(config,clock)
    subscriber.start=Mock();subscriber.close=Mock()
    hardware=FakeHardware()
    def sample():
        start=timestamp()
        clock.sleep(.1)
        subscriber.ingest(payload(int(clock()*1000),humidity=19))
        return {'values':dict.fromkeys(FEATURES),'sources':dict.fromkeys(FEATURES),'issues':{},'raw':[],
                'sampled_at':timestamp(),'started_at':start,'status':'DISCONNECTED','error':'offline'}
    hardware.sample=sample
    result=Collector(config,hardware,subscriber,clock,clock.sleep,Mock()).run()
    assert result['completion_status']=='COMPLETE' and result['total_rows']==3
    assert result['valid_target_measurements']==3 and result['missing_humidity_rows']==3
    assert result['timestamp_inconsistencies']==0
    with open(result['csv_path'],newline='',encoding='utf-8') as stream:
        rows=list(csv.DictReader(stream))
    assert all(row['temperature_c']=='31.3' and row['humidity_pct']=='' for row in rows)
    assert all(row['hardware_status']=='DISCONNECTED' and row['raw_humidity']=='19' for row in rows)
    assert all(float(row['sensor_age_ms'])==0 for row in rows)
    assert len(list(config['output_directory'].glob('*.mqtt.jsonl.gz')))==1


def test_journal_failure_is_not_silenced(config):
    s=connected_subscriber(config,lambda:1)
    s.event_sink=Mock(side_effect=OSError('disk full'))
    s.ingest(payload())
    assert s.journal_error=='MQTT audit journal write failed'


def test_intentional_disconnect_is_not_an_interruption(config):
    s=connected_subscriber(config,lambda:1)
    s.client=Mock()
    s.client.disconnect.side_effect=lambda:s.on_disconnect(s.client,None,None,None,None)
    s.close()
    assert s.interruptions==0 and not s.connected
    s.client.loop_stop.assert_called_once()


def test_compact_schema_and_lossless_hardware_evidence(config):
    import gzip
    sensors=discover({'Children':[
        leaf('CPU Total','/intelcpu/0/load/0','Load','23.4 %'),
        leaf('CPU Package','/intelcpu/0/power/0','Power','NaN'),
        leaf('CPU Memory','/intelcpu/0/power/3','Power','0.0 W')]})
    mapping=build_mapping(sensors)
    values,sources,issues=extract(sensors,mapping)
    hw={'raw':sensors,'sources':sources,'issues':issues,'started_at':utc_now(),
        'sampled_at':utc_now(),'status':'VALID','error':None,'duration_ms':10}
    storage=SessionStorage(config['output_directory'],'lossless')
    for _ in range(3):
        sample_id,provenance=storage.append_hardware(hw,mapping)
        storage.append({'hardware_audit_id':sample_id,'provenance_id':provenance})
    storage.close()
    manifest=json.loads(storage.mapping_path.read_text())
    records=list(read_events(storage.hardware_path))
    assert len(records)==3 and len(manifest['sensor_schemas'])==1
    assert len(manifest['provenance_profiles'])==1
    assert all(restore_hardware(record,manifest)==sensors for record in records)
    assert set(CANDIDATE_FEATURES)=={'cpu_usage_pct','cpu_temperature_c','cpu_package_power_w',
        'cpu_cores_power_w','cpu_platform_power_w','cpu_frequency_mhz','cpu_voltage_v',
        'gpu_usage_pct','ram_usage_pct','storage_temperature_c'}
    assert not set(FIELDS)&{'hardware_raw','raw_payload_base64','feature_sources','gpu_temperature_c','fan_speed_rpm'}
    assert not set(manifest['roles']['candidate_inputs'])&{'temperature_c','humidity_pct','raw_humidity',
        'validation_errors','sensor_status','timestamp_consistent','mqtt_sequence','sensor_age_ms'}


def test_audit_schema_and_provenance_changes_are_retained(config):
    storage=SessionStorage(config['output_directory'],'changes')
    h=FakeHardware().sample()
    storage.append_hardware(h,build_mapping([]))
    h['raw']=discover(leaf('CPU Total','/intelcpu/0/load/0','Load','0 %'))
    h['sources']['cpu_usage_pct']='LibreHardwareMonitor'
    storage.append_hardware(h,build_mapping(h['raw']))
    storage.close()
    manifest=json.loads(storage.mapping_path.read_text())
    records=list(read_events(storage.hardware_path))
    assert len(manifest['sensor_schemas'])==2 and len(manifest['provenance_profiles'])==2
    assert restore_hardware(records[0],manifest)==[]
    assert restore_hardware(records[1],manifest)[0]['raw_value']=='0 %'


def test_phase_alignment_reduces_age_without_future_samples_or_duplicates(config,monkeypatch):
    from datetime import datetime,timezone
    clock=Clock()
    config=config|{'mqtt_phase_alignment':True}
    def timestamp():
        return datetime.fromtimestamp(1800000000+clock(),timezone.utc).isoformat(timespec='milliseconds').replace('+00:00','Z')
    monkeypatch.setattr('thermal_monitoring.data_collector.utc_now',timestamp)
    monkeypatch.setattr('thermal_monitoring.mqtt_client.utc_now',timestamp)
    subscriber=connected_subscriber(config,clock)
    subscriber.start=Mock();subscriber.close=Mock()
    publications=[.37,2.375,4.380,6.385]
    def sleep(seconds):
        end=clock()+seconds
        while publications and publications[0]<=end:
            clock.now=publications.pop(0)
            subscriber.ingest(payload(int(clock()*1000)))
        clock.now=end
    h=FakeHardware()
    def sample():
        start=timestamp();clock.sleep(.02)
        return {'values':dict.fromkeys(FEATURES),'sources':dict.fromkeys(FEATURES),'issues':{},'raw':[],
                'started_at':start,'sampled_at':timestamp(),'duration_ms':20,'status':'DISCONNECTED','error':'offline'}
    h.sample=sample
    result=Collector(config,h,subscriber,clock,sleep,Mock()).run()
    with open(result['csv_path'],newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
    assert result['completion_status']=='COMPLETE' and len(rows)==3
    assert result['valid_target_measurements']==3 and result['timestamp_inconsistencies']==0
    assert all(0<=float(row['sensor_age_ms'])<40 for row in rows)
    assert len({row['uptime_ms'] for row in rows})==3
    assert all(row['sampling_trigger']=='MQTT_ALIGNED' for row in rows)
    assert result['startup_wait_seconds_actual']>=.37


def test_phase_alignment_dropout_keeps_watchdog_and_can_stop_during_warmup(config):
    clock=Clock()
    subscriber=SensorSubscriber(config,monotonic=clock)
    subscriber.start=Mock();subscriber.close=Mock()
    result=Collector(config|{'mqtt_phase_alignment':True},FakeHardware(),subscriber,clock,clock.sleep,Mock()).run()
    assert result['total_rows']==3 and result['status_counts']['DISCONNECTED']==3
    assert result['completion_status']=='COMPLETE'
    assert result['startup_wait_seconds_actual']==3
    clock=Clock()
    collector=Collector(config|{'mqtt_phase_alignment':True},FakeHardware(),subscriber,clock,clock.sleep,Mock())
    def stop_sleep(seconds):
        clock.sleep(seconds);collector.stop()
    collector.sleep=stop_sleep
    result=collector.run()
    assert result['completion_status']=='INTERRUPTED' and result['total_rows']==0


def test_packet_arriving_during_audit_io_cannot_label_earlier_acquisition(config,monkeypatch):
    config=config|{'duration_seconds':2}
    clock=Clock()
    subscriber=connected_subscriber(config,clock)
    subscriber.start=Mock();subscriber.close=Mock()
    subscriber.start=Mock(side_effect=lambda:subscriber.ingest(payload(1000,temperature=31)))
    original=SessionStorage.append_hardware
    def slow_audit(storage,hardware,mapping):
        clock.sleep(.1)
        subscriber.ingest(payload(2000,temperature=32))
        return original(storage,hardware,mapping)
    monkeypatch.setattr(SessionStorage,'append_hardware',slow_audit)
    metadata=Collector(config,FakeHardware(),subscriber,clock,clock.sleep,Mock()).run()
    with open(metadata['csv_path'],encoding='utf-8',newline='') as stream:row=next(csv.DictReader(stream))
    assert row['temperature_c']=='31.0' and row['mqtt_sequence']=='1'
    assert len(list(read_events(Path(metadata['csv_path']).with_suffix('.mqtt.jsonl.gz'))))==2
