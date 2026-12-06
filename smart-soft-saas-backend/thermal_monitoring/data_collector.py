"""Synchronized raw acquisition. Default six hours; use --duration-minutes 2 first."""
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
from collections import Counter
from datetime import datetime
import json
import logging
import math
import time
import uuid
from app_environment import require_local_hardware
from thermal_monitoring.configuration import load_config
from thermal_monitoring.data_validator import utc_now
from thermal_monitoring.dashboard import Dashboard
from thermal_monitoring.hardware_client import HardwareClient
from thermal_monitoring.mqtt_client import SensorSubscriber
from thermal_monitoring.sensor_mapping import FEATURES
from thermal_monitoring.storage import CANDIDATE_FEATURES, SessionStorage, write_json

LOG = logging.getLogger(__name__)


class Collector:
    def __init__(self, config, hardware=None, subscriber=None, clock=time.monotonic, sleep=time.sleep, dashboard=None):
        require_local_hardware()
        self.config, self.clock, self.sleep = config, clock, sleep
        self.hardware = hardware or HardwareClient(config)
        self.subscriber = subscriber or SensorSubscriber(config)
        self.dashboard = dashboard or Dashboard()
        self.stop_requested = False

    def stop(self):
        self.stop_requested = True

    def await_recent_event(self, deadline, after_sequence=None):
        """Bounded causal phase tracking; outages never prevent hardware watchdog sampling."""
        while not self.stop_requested:
            now = self.clock()
            event = self.subscriber.peek(now)
            if (event and event['sequence'] != after_sequence and not event['retained']
                    and now-event['received_mono'] <= self.config.get('alignment_wait_seconds', .25)):
                return event
            if now >= deadline:
                return None
            self.sleep(min(.01, deadline-now))
        return None

    def run(self):
        config = self.config
        duration, interval = config['duration_seconds'], config['interval_seconds']
        session_id = datetime.now().strftime('thermal_%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:12]
        storage = SessionStorage(config['output_directory'], session_id)
        self.subscriber.event_sink = storage.append_event
        log_handler = logging.FileHandler(storage.path.with_suffix('.log'), encoding='utf-8')
        log_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s %(message)s'))
        logger = logging.getLogger('thermal_monitoring')
        logger.addHandler(log_handler)
        logger.setLevel(logging.INFO)
        start, started_at = self.clock(), utc_now()
        start_wall = datetime.fromisoformat(started_at.replace('Z', '+00:00')).timestamp()
        stats, feature_counts, source_counts = Counter(), Counter(), Counter()
        deltas, ages, clock_adjustments, http_durations, mqtt_waits = [], [], [], [], []
        completion, failure, last_row, tick = 'COMPLETE', None, None, 0
        metadata = {'session_id': session_id, 'started_at': started_at,
                    'planned_duration_seconds': duration, 'interval_seconds': interval,
                    'theoretical_rows': math.ceil(duration / interval), 'completion_status': 'RUNNING',
                    'csv_path': str(storage.path),
                    'configuration': {k: str(v) if k == 'output_directory' else v for k,v in config.items()},
                    'dataset_schema_version':2,
                    'roles':storage.manifest['roles'],
                    'audit_manifest':storage.mapping_path.name,
                    'sensor_placement':config.get('sensor_placement','NOT RECORDED'),
                    'synchronization_definition': 'Causal MQTT phase tracking with bounded wait, independent monotonic watchdog on dropout. Actual row cutoff follows hardware completion; select latest reception <= cutoff. UTC delta is HTTP completion minus reception; unknown physical sampling time is not inferred.',
                    'limits': 'No device UTC; HTTP cache age unknown. DHT11 cannot establish true exhaust-air temperature without placement/calibration validation.'}
        write_json(storage.metadata_path, metadata)
        try:
            self.subscriber.start()
            alignment = config.get('mqtt_phase_alignment',False)
            if alignment:
                warmup = self.clock()
                self.await_recent_event(warmup+config.get('startup_wait_seconds',3))
                metadata['startup_wait_seconds_actual'] = self.clock()-warmup
                # The recording lasts the full requested interval after bounded subscription warmup.
                start, started_at = self.clock(), utc_now()
                start_wall = datetime.fromisoformat(started_at.replace('Z','+00:00')).timestamp()
                metadata['started_at'] = started_at
                write_json(storage.metadata_path,metadata)
            scheduled = start
            while not self.stop_requested:
                if scheduled >= start + duration or tick >= math.ceil(duration/interval):
                    break
                now = self.clock()
                if now < scheduled:
                    self.sleep(min(scheduled-now, start+duration-now))
                if self.clock() >= start + duration:
                    break
                wait_started = self.clock()
                trigger_event = None
                if alignment:
                    trigger_event = self.await_recent_event(
                        min(scheduled+config.get('alignment_wait_seconds',.25),start+duration),
                        self.subscriber.last_used)
                wait_ms = (self.clock()-wait_started)*1000
                if self.stop_requested or self.clock() >= start+duration:
                    break
                acquisition_start = self.clock()
                hardware = self.hardware.sample()
                # Freeze eligibility before audit I/O: packets arriving while persisting
                # evidence cannot retroactively become labels for this acquisition.
                cutoff, timestamp = self.clock(), utc_now()
                hardware_id, provenance = storage.append_hardware(hardware,self.hardware.mapping)
                if getattr(self.subscriber, 'journal_error', None):
                    raise OSError(self.subscriber.journal_error)
                if cutoff >= start + duration:
                    stats['deadline_overruns'] += 1
                    break
                event, status, age = self.subscriber.select(cutoff)
                elapsed = cutoff-start
                wall_elapsed = datetime.fromisoformat(timestamp.replace('Z', '+00:00')).timestamp()-start_wall
                adjustment = (wall_elapsed-elapsed)*1000
                delta = None
                if event:
                    delta = (datetime.fromisoformat(hardware['sampled_at'].replace('Z', '+00:00'))-
                             datetime.fromisoformat(event['received_at'].replace('Z', '+00:00'))).total_seconds()*1000
                consistent = abs(adjustment) < 1000 and (delta is None or delta >= -1)
                row = {'timestamp': timestamp, 'elapsed_seconds': round(elapsed,6), 'session_id': session_id,
                       **{f:hardware['values'][f] for f in CANDIDATE_FEATURES}, 'temperature_c': event.get('temperature_c') if status == 'VALID' else None,
                       'humidity_pct': event.get('humidity_pct') if status == 'VALID' else None,
                       'sensor_status': status, 'sensor_age_ms': age, 'mqtt_received_at': event.get('received_at'),
                       'hardware_sampled_at': hardware['sampled_at'], 'hardware_started_at': hardware['started_at'],
                       'synchronization_delta_ms': delta, 'hardware_status': hardware['status'],
                       'uptime_ms': event.get('uptime_ms'),
                       'raw_humidity': event.get('raw_humidity'), 'mqtt_sequence': event.get('sequence'),
                       'esp32_restart': event.get('restart',False), 'mqtt_retained': event.get('retained',False),
                       'mqtt_connected': self.subscriber.connected, 'mqtt_subscribed': self.subscriber.subscribed,
                       'validation_errors': json.dumps(event.get('errors',[]),separators=(',',':')),
                       'hardware_audit_id':hardware_id, 'provenance_id':provenance,
                       'http_duration_ms':hardware.get('duration_ms'), 'mqtt_wait_ms':wait_ms,
                       'sampling_trigger':'MQTT_ALIGNED' if trigger_event else 'WATCHDOG',
                       'schedule_lag_ms': (acquisition_start-scheduled)*1000,
                       'clock_adjustment_ms': adjustment, 'timestamp_consistent': consistent}
                storage.append(row)
                last_row = row
                stats['rows'] += 1
                stats[status] += 1
                stats['missing_humidity_rows'] += row['humidity_pct'] is None
                stats['timestamp_inconsistencies'] += not consistent
                for feature, value in hardware['values'].items():
                    feature_counts[feature] += value is not None
                    if value is not None:
                        source_counts[f'{feature}:{hardware["sources"][feature]}'] += 1
                if delta is not None:
                    deltas.append(delta)
                if age is not None:
                    ages.append(age)
                clock_adjustments.append(adjustment)
                mqtt_waits.append(wait_ms)
                if hardware.get('duration_ms') is not None:
                    http_durations.append(hardware['duration_ms'])
                for error in event.get('errors',[]):
                    stats['validation:'+error] += 1
                if hardware['error'] and (stats['rows'] == 1 or hardware['error'] != getattr(self,'last_http_error',None)):
                    LOG.warning('Hardware HTTP error: %s', hardware['error'])
                self.last_http_error = hardware['error']
                self.dashboard.update(row,duration,stats['rows'],stats['VALID'],storage.path)
                tick += 1
                # Follow actual publication phase, never processing completion + interval.
                # If no recent message exists, retain an independent monotonic watchdog grid.
                if alignment and event and not event['retained'] and age is not None and age <= config.get('alignment_wait_seconds',.25)*1000:
                    scheduled = event['received_mono']+interval
                else:
                    scheduled += interval
                while scheduled < self.clock() and scheduled < start+duration:
                    scheduled += interval
                    stats['skipped_ticks'] += 1
                if stats['rows'] % 30 == 0:
                    write_json(storage.metadata_path, metadata | {'total_rows': stats['rows'], 'last_flushed_at': utc_now()})
            if self.stop_requested:
                completion = 'INTERRUPTED'
        except KeyboardInterrupt:
            completion = 'INTERRUPTED'
            LOG.info('Ctrl+C: finishing session safely')
        except Exception as exc:
            completion, failure = 'FAILED', f'{type(exc).__name__}: {exc}'
            LOG.exception('Acquisition failed')
        finally:
            if completion == 'COMPLETE' and not self.stop_requested:
                remaining = start+duration-self.clock()
                if remaining > 0:
                    try:
                        self.sleep(remaining)
                    except KeyboardInterrupt:
                        completion = 'INTERRUPTED'
            for close in (self.subscriber.close,self.hardware.close,storage.close):
                try:
                    close()
                except Exception as exc:
                    LOG.exception('Cleanup failure')
                    completion, failure = 'FAILED', f'Cleanup: {exc}'
            # Network callbacks have stopped: counters now match the complete event journal.
            mqtt_metrics = {key: getattr(self.subscriber,key) for key in ['received','invalid','duplicates','restarts','interruptions']}
            def summary(values):
                return {'count':len(values), 'min': min(values) if values else None,
                        'mean':sum(values)/len(values) if values else None, 'max':max(values) if values else None}
            quality = {'total_rows':stats['rows'], 'valid_target_measurements':stats['VALID'],
                       'missing_target_rows':stats['rows']-stats['VALID'],
                       'missing_humidity_rows':stats['missing_humidity_rows'],
                       'status_counts':{k:stats[k] for k in ['VALID','MISSING','STALE','DUPLICATE','INVALID','DISCONNECTED']},
                       'feature_available_rows':{f:feature_counts[f] for f in FEATURES},
                       'feature_missing_rows':{f:stats['rows']-feature_counts[f] for f in FEATURES},
                       'feature_sources':dict(source_counts), 'synchronization_delta_ms':summary(deltas),
                       'sensor_age_ms':summary(ages), 'clock_adjustment_ms':summary(clock_adjustments),
                       'http_duration_ms':summary(http_durations), 'mqtt_wait_ms':summary(mqtt_waits),
                       'validation_counts':{k.removeprefix('validation:'):v for k,v in stats.items() if k.startswith('validation:')},
                       'timestamp_inconsistencies':stats['timestamp_inconsistencies'],
                       'skipped_ticks':stats['skipped_ticks'], 'deadline_overruns':stats['deadline_overruns']}
            metadata.update(ended_at=utc_now(), actual_duration_seconds=self.clock()-start,
                            completion_status=completion, error=failure,
                            sensor_mapping_reference=storage.mapping_path.name,
                            feature_availability=quality['feature_available_rows'], mqtt=mqtt_metrics,
                            mqtt_interruptions=mqtt_metrics['interruptions'], http_interruptions=self.hardware.interruptions,
                            http_failed_requests=self.hardware.http_failures, **quality)
            write_json(storage.quality_path,quality)
            metadata['audit_records'] = {'hardware':storage.hardware_journal.records,'mqtt':storage.journal.records}
            metadata['storage_bytes'] = {path.name:path.stat().st_size for path in
                [storage.path,storage.hardware_path,storage.mqtt_path,storage.mapping_path]}
            write_json(storage.metadata_path,metadata)
            if last_row:
                final_row = last_row | {'elapsed_seconds':self.clock()-start}
                self.dashboard.update(final_row,duration,stats['rows'],stats['VALID'],storage.path,final=True)
            print(f"Session {completion}: {stats['rows']} rows, {stats['VALID']} valid targets. Metadata: {storage.metadata_path}",flush=True)
            logger.removeHandler(log_handler)
            log_handler.close()
        return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    durations = parser.add_mutually_exclusive_group()
    durations.add_argument('--duration-minutes',type=float)
    durations.add_argument('--duration-hours',type=float)
    parser.add_argument('--interval-seconds',type=float)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.duration_minutes is not None:
        config['duration_seconds'] = args.duration_minutes*60
    if args.duration_hours is not None:
        config['duration_seconds'] = args.duration_hours*3600
    if args.interval_seconds is not None:
        config['interval_seconds'] = args.interval_seconds
    for key in ('duration_seconds','interval_seconds'):
        if not math.isfinite(config[key]) or config[key] <= 0:
            parser.error(f'{key} must be finite and positive')
    metadata = Collector(config).run()
    return 1 if metadata['completion_status'] == 'FAILED' else 130 if metadata['completion_status'] == 'INTERRUPTED' else 0


if __name__ == '__main__':
    raise SystemExit(main())
