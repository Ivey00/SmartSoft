"""Compact analysis CSV and lossless dictionary-encoded, compressed audit streams."""
import csv
import gzip
import hashlib
import json
import os
import zlib
from pathlib import Path
from .sensor_mapping import FEATURES
from .data_validator import number

CANDIDATE_FEATURES = [f for f in FEATURES if f not in ('gpu_temperature_c', 'fan_speed_rpm')]
FIELDS = ['timestamp', 'elapsed_seconds', 'session_id', *CANDIDATE_FEATURES,
          'temperature_c', 'humidity_pct', 'raw_humidity', 'sensor_status', 'validation_errors',
          'sensor_age_ms', 'hardware_status', 'mqtt_received_at', 'hardware_started_at',
          'hardware_sampled_at', 'synchronization_delta_ms', 'http_duration_ms', 'mqtt_wait_ms',
          'sampling_trigger', 'schedule_lag_ms', 'clock_adjustment_ms', 'timestamp_consistent',
          'uptime_ms', 'mqtt_sequence', 'hardware_audit_id', 'provenance_id', 'esp32_restart',
          'mqtt_retained', 'mqtt_connected', 'mqtt_subscribed']


def write_json(path, data):
    temporary = Path(str(path) + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_events(path):
    """Read a finalized gzip journal; truncated/crashed streams require recovery review."""
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


class CompressedJournal:
    def __init__(self, path):
        self.file = Path(path).open('xb')
        self.compressed = gzip.GzipFile(fileobj=self.file, mode='wb', mtime=0)
        self.records = 0

    def append(self, event):
        self.compressed.write((json.dumps(event, separators=(',', ':'), ensure_ascii=True, allow_nan=False)+'\n').encode('utf-8'))
        # A sync-flushed gzip stream retains readable deflate blocks up to each flushed record.
        self.compressed.flush(zlib.Z_SYNC_FLUSH)
        self.file.flush()
        os.fsync(self.file.fileno())
        self.records += 1

    def close(self):
        self.compressed.close()
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()


def restore_hardware(record, manifest):
    """Reconstruct every original discovered leaf, including invalid/missing raw values."""
    schema = manifest['sensor_schemas'][record['schema_id']]
    if len(schema) != len(record['raw_values']):
        raise ValueError('Audit schema/value length mismatch')
    return [definition | {'raw_value':raw, 'value':number(raw, unit=True)}
            for definition,raw in zip(schema,record['raw_values'])]


class SessionStorage:
    def __init__(self, directory, session_id):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f'{session_id}.csv'
        self.metadata_path = self.path.with_suffix('.metadata.json')
        self.quality_path = self.path.with_suffix('.quality.json')
        self.mapping_path = self.path.with_suffix('.audit_manifest.json')
        self.hardware_path = self.path.with_suffix('.hardware.jsonl.gz')
        self.mqtt_path = self.path.with_suffix('.mqtt.jsonl.gz')
        self.stream = self.path.open('x', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.stream, fieldnames=FIELDS)
        self.writer.writeheader()
        self.stream.flush()
        self.journal = CompressedJournal(self.mqtt_path)
        self.hardware_journal = CompressedJournal(self.hardware_path)
        self.manifest = {'schema_version':2, 'csv_fields':FIELDS,
                         'roles':{'candidate_inputs':CANDIDATE_FEATURES, 'target':['temperature_c'],
                                  'auxiliary_only':['humidity_pct','raw_humidity'],
                                  'never_automatically_predictors':[f for f in FIELDS if f not in CANDIDATE_FEATURES]},
                         'unavailable_candidates':['gpu_temperature_c','fan_speed_rpm'],
                         'excluded_measurement':'CPU Memory Power: known constant 0 W',
                         'sensor_schemas':{},'provenance_profiles':{},
                         'references':{'mqtt':self.mqtt_path.name,'hardware':self.hardware_path.name},
                         'reconstruction':'Each raw_values entry joins the corresponding sensor_schemas entry by index; parsed value uses data_validator.number(raw, unit=True). Mapping and feature sources join via provenance_id.'}
        write_json(self.mapping_path,self.manifest)

    def append_event(self, event):
        self.journal.append(event)

    def _register(self, category, value):
        digest = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),allow_nan=False).encode()).hexdigest()
        if digest not in self.manifest[category]:
            self.manifest[category][digest] = value
            # Persist dictionaries before any journal/CSV record can reference them.
            write_json(self.mapping_path, self.manifest)
        return digest

    def append_hardware(self, hardware, mapping):
        schema = [{k:v for k,v in s.items() if k not in ('raw_value','value')} for s in hardware['raw']]
        schema_id = self._register('sensor_schemas', schema)
        profile = {'feature_sources':hardware['sources'],
                   'mapping':{f:{k:v for k,v in spec.items() if k != 'available_at_discovery'} for f,spec in mapping.items()}}
        provenance = self._register('provenance_profiles',profile)
        sample_id = self.hardware_journal.records+1
        self.hardware_journal.append({'sample_id':sample_id,'schema_id':schema_id,'provenance_id':provenance,
                                      'raw_values':[s['raw_value'] for s in hardware['raw']],
                                      'started_at':hardware['started_at'],'sampled_at':hardware['sampled_at'],
                                      'status':hardware['status'],'error':hardware['error'],
                                      'issues':hardware['issues'],'duration_ms':hardware.get('duration_ms')})
        return sample_id, provenance

    def append(self, row):
        self.writer.writerow(row)
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def close(self):
        try:
            self.stream.close()
        finally:
            try:
                self.journal.close()
            finally:
                self.hardware_journal.close()
