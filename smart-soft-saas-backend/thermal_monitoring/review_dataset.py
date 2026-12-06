"""Reproducible read-only dataset/storage audit. Writes reports inside this module."""
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import argparse
import csv
import hashlib
import json
from pathlib import Path
import pandas as pd
from thermal_monitoring.storage import CANDIDATE_FEATURES, FIELDS, read_events, restore_hardware
from thermal_monitoring.sensor_mapping import extract


def csv_field_bytes(value):
    if any(c in value for c in ',"\r\n'):
        value='"'+value.replace('"','""')+'"'
    return len(value.encode('utf-8'))


def inspect_csv(path):
    with path.open(newline='',encoding='utf-8-sig') as stream:
        reader=csv.DictReader(stream);columns=reader.fieldnames;rows=list(reader)
    frame=pd.read_csv(path)
    sizes={c:csv_field_bytes(c)+sum(csv_field_bytes(r[c]) for r in rows) for c in columns}
    structure=(len(columns)-1+2)*(len(rows)+1)
    bom=3 if path.read_bytes().startswith(b'\xef\xbb\xbf') else 0
    if sum(sizes.values())+structure+bom!=path.stat().st_size:
        raise ValueError('Unexpected CSV encoding/newline convention; byte accounting is not exact')
    profiles={}
    for c in columns:
        values=frame[c]
        p={'pandas_inferred_dtype':str(values.dtype),'missing':int(values.isna().sum()),
           'missing_pct':float(values.isna().mean()*100),'unique_nonmissing':int(values.nunique()),
           'encoded_field_bytes_including_header':sizes[c],
           'example_values':[r[c] for r in rows[:5]]}
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            p['min']=float(values.min()) if values.notna().any() else None
            p['max']=float(values.max()) if values.notna().any() else None
        profiles[c]=p
    return {'path':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'bytes':path.stat().st_size,'rows':len(rows),'columns':columns,'profile':profiles,
            'column_encoded_bytes':sizes,'csv_structure_bytes':structure,'bom_bytes':bom},rows,frame


def describe(series):
    s=series.dropna()
    return {'count':len(s),'min':float(s.min()) if len(s) else None,
            'mean':float(s.mean()) if len(s) else None,'median':float(s.median()) if len(s) else None,
            'p95':float(s.quantile(.95)) if len(s) else None,'max':float(s.max()) if len(s) else None}


def timing(frame):
    rx=pd.to_datetime(frame.mqtt_received_at,utc=True)
    started=pd.to_datetime(frame.hardware_started_at,utc=True)
    completed=pd.to_datetime(frame.hardware_sampled_at,utc=True)
    return {'synchronization_delta_ms':describe(frame.synchronization_delta_ms),
            'request_duration_utc_ms':describe((completed-started).dt.total_seconds()*1000),
            'mqtt_age_at_request_start_ms':describe((started-rx).dt.total_seconds()*1000),
            'schedule_lag_ms':describe(frame.schedule_lag_ms),
            'row_interval_seconds':describe(pd.to_datetime(frame.timestamp,utc=True).diff().dt.total_seconds())}


def review(baseline,session,output):
    output.mkdir(parents=True,exist_ok=True)
    old,old_rows,old_frame=inspect_csv(baseline)
    new,rows,frame=inspect_csv(session)
    metadata=json.loads(session.with_suffix('.metadata.json').read_text())
    manifest_path=session.with_suffix('.audit_manifest.json')
    manifest=json.loads(manifest_path.read_text())
    hardware=list(read_events(session.with_suffix('.hardware.jsonl.gz')))
    mqtt=list(read_events(session.with_suffix('.mqtt.jsonl.gz')))
    hardware_by_id={r['sample_id']:r for r in hardware};mqtt_by_id={r['sequence']:r for r in mqtt}
    assert len(hardware_by_id)==len(hardware) and len(mqtt_by_id)==len(mqtt)
    assert list(frame.columns)==FIELDS
    for r in rows:
        h=hardware_by_id[int(r['hardware_audit_id'])]
        assert h['provenance_id']==r['provenance_id']
        assert h['sampled_at']==r['hardware_sampled_at']
        sensors=restore_hardware(h,manifest)
        profile=manifest['provenance_profiles'][r['provenance_id']]
        values,_,_=extract(sensors,profile['mapping'])
        for feature in CANDIDATE_FEATURES:
            if profile['feature_sources'][feature]=='LibreHardwareMonitor':
                assert r[feature] and abs(float(r[feature])-values[feature])<1e-8
        if r['mqtt_sequence']:
            event=mqtt_by_id[int(r['mqtt_sequence'])]
            assert event['received_at']==r['mqtt_received_at']
            assert event['raw_humidity']==r['raw_humidity']
            assert pd.Timestamp(event['received_at'])<=pd.Timestamp(r['timestamp'])
            if r['sensor_status']=='VALID':
                assert float(r['temperature_c'])==event['temperature_c']
    accepted=frame[frame.sensor_status=='VALID']
    assert not accepted.mqtt_sequence.duplicated().any()
    assert metadata['mqtt']['received']==len(mqtt)
    assert metadata['audit_records']['hardware']==len(hardware)
    assert frame.timestamp_consistent.all()
    files={p.name:p.stat().st_size for p in session.parent.glob(session.stem+'.*') if p.is_file()}
    dynamic=[session.name,session.with_suffix('.hardware.jsonl.gz').name,session.with_suffix('.mqtt.jsonl.gz').name]
    # Data streams grow with rows/messages; manifest and summary files are observed fixed overhead.
    factor=10800/len(rows)
    projected_streams={name:round(files[name]*factor) for name in dynamic}
    overhead=sum(size for name,size in files.items() if name not in dynamic)
    summary={'baseline':old,'optimized':new,'synchronization_before':timing(old_frame),
             'synchronization_after':timing(frame),'metadata':metadata,
             'feature_statistics':{f:new['profile'][f] for f in CANDIDATE_FEATURES},
             'csv_reduction_pct':(1-new['bytes']/old['bytes'])*100,
             'session_file_bytes':files,'session_total_bytes':sum(files.values()),
             'six_hour_estimate':{'stream_bytes':projected_streams,'observed_fixed_overhead_bytes':overhead,
                                  'total_bytes':sum(projected_streams.values())+overhead,
                                  'assumptions':'Same 2s cadence and sensor set; dictionary versions/units, interruptions and log volume can change overhead. Estimate is not a disk-space guarantee.'},
             'audit_verification':{'csv_rows':len(rows),'hardware_records':len(hardware),'mqtt_records':len(mqtt),
                                  'schema_versions':len(manifest['sensor_schemas']),
                                  'source_profiles':len(manifest['provenance_profiles']),
                                  'all_rows_resolve_references':True,'all_LHM_features_reconstruct_exactly':True,
                                  'valid_labels_use_unique_messages':True,'causal_reception_cutoffs_verified':True},
             'valid_target_pct':float((frame.sensor_status=='VALID').mean()*100),
             'humidity_invalid_rows':int(frame.validation_errors.str.contains('HUMIDITY_INVALID').sum()),
             'unavailable_sensors':['gpu_temperature_c','fan_speed_rpm'],
             'excluded_sensors':['CPU Memory Power']}
    old_journal=baseline.with_suffix('.mqtt.jsonl')
    if old_journal.exists():
        baseline_events=[json.loads(line) for line in old_journal.read_text().splitlines()]
        summary['baseline_mqtt_reception_interval_ms']=describe(pd.Series(pd.to_datetime([e['received_at'] for e in baseline_events],utc=True)).diff().dt.total_seconds()*1000)
    original_snapshot=output/'original_dataset_inspection.json'
    if original_snapshot.exists():
        hashes=json.loads(original_snapshot.read_text()).get('all_previous_files_sha256',{})
        unchanged={name:Path(name).exists() and hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest for name,digest in hashes.items()}
        assert all(unchanged.values())
        summary['previous_recordings_unchanged_sha256']=unchanged
    (output/'dataset_architecture_review.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    with (output/'optimized_dataset_five_rows.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows[:5])
    with (output/'column_storage_and_quality.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['dataset','column','pandas_inferred_dtype','missing','missing_pct','unique_nonmissing','encoded_field_bytes_including_header']);writer.writeheader()
        for label,profile in [('original',old),('optimized',new)]:
            for c,p in profile['profile'].items():
                writer.writerow({'dataset':label,'column':c,**{k:p[k] for k in writer.fieldnames[2:]}})
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True);p.add_argument('--session',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path(__file__).with_name('reports'))
    args=p.parse_args();result=review(args.baseline,args.session,args.output)
    print(json.dumps({k:result[k] for k in ['csv_reduction_pct','session_file_bytes','six_hour_estimate','valid_target_pct','audit_verification']},indent=2))


if __name__=='__main__':main()
