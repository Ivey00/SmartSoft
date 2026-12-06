"""Paho v2 callbacks and locked reception history; subscriber only."""
from collections import deque
import logging
import threading
import time
from app_environment import require_local_hardware
import paho.mqtt.client as mqtt
from .data_validator import parse_payload, utc_now

LOG = logging.getLogger(__name__)


class SensorSubscriber:
    def __init__(self, config, monotonic=time.monotonic):
        require_local_hardware()
        self.config = config
        self.monotonic = monotonic
        self.lock = threading.RLock()
        self.events = deque(maxlen=512)
        self.connected = False
        self.subscribed = False
        self.interruptions = 0
        self.received = self.invalid = self.duplicates = self.restarts = 0
        self.previous_uptime = None
        self.last_used = None
        self.event_sink = None
        self.stopping = False
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.client.on_connect = self.on_connect
        self.client.on_disconnect = self.on_disconnect
        self.client.on_message = self.on_message
        self.client.on_subscribe = self.on_subscribe
        self.client.reconnect_delay_set(config['reconnect_min_seconds'], config['reconnect_max_seconds'])

    def on_connect(self, client, userdata, flags, reason_code, properties):
        with self.lock:
            self.connected = not reason_code.is_failure
            self.subscribed = False
        if self.connected:
            client.subscribe(self.config['mqtt_topic'], qos=1)
        LOG.info('MQTT connection: %s', reason_code)

    def on_subscribe(self, client, userdata, mid, reason_codes, properties):
        with self.lock:
            self.subscribed = bool(reason_codes) and all(not code.is_failure for code in reason_codes)
        LOG.info('MQTT subscription accepted=%s', self.subscribed)

    def on_disconnect(self, client, userdata, flags, reason_code, properties):
        with self.lock:
            if self.connected and not self.stopping:
                self.interruptions += 1
            self.connected = self.subscribed = False
        LOG.info('MQTT disconnected: %s', reason_code)

    def on_message(self, client, userdata, message):
        self.ingest(message.payload, retained=message.retain)

    def ingest(self, payload, retained=False):
        # Capture callback reception before parsing or potentially waiting for disk/selection locks.
        received_mono, received_at = self.monotonic(), utc_now()
        with self.lock:
            event = parse_payload(payload, self.config)
            event.update(received_at=received_at, received_mono=received_mono, retained=retained)
            uptime = event['uptime_ms']
            event['duplicate'] = uptime is not None and uptime == self.previous_uptime
            event['restart'] = uptime is not None and self.previous_uptime is not None and uptime < self.previous_uptime
            if uptime is not None and not retained:
                self.previous_uptime = uptime
            self.received += 1
            self.invalid += bool(event['errors'])
            self.duplicates += event['duplicate']
            self.restarts += event['restart']
            event['sequence'] = self.received
            self.events.append(event)
            if self.event_sink is not None:
                try:
                    self.event_sink(event)
                except (OSError, ValueError):
                    # Persisting failures must be visible and terminate acquisition, not kill the MQTT thread.
                    self.journal_error = 'MQTT audit journal write failed'
                    LOG.exception(self.journal_error)

    def peek(self, cutoff):
        """Non-consuming observation for causal scheduling; never selects future receptions."""
        with self.lock:
            return next((e.copy() for e in reversed(self.events) if e['received_mono'] <= cutoff), None)

    def select(self, cutoff):
        with self.lock:
            event = next((e.copy() for e in reversed(self.events) if e['received_mono'] <= cutoff), None)
            connected = self.connected and self.subscribed
            if event is None:
                return {}, 'MISSING' if connected else 'DISCONNECTED', None
            age = (cutoff - event['received_mono']) * 1000
            if event['retained'] or age > self.config['freshness_seconds'] * 1000:
                status = 'STALE'
            elif not connected:
                status = 'DISCONNECTED'
            elif any(not error.startswith('HUMIDITY_') for error in event['errors']):
                status = 'MISSING' if 'TEMPERATURE_MISSING' in event['errors'] else 'INVALID'
            elif event['duplicate'] or event['sequence'] == self.last_used:
                status = 'DUPLICATE'
            else:
                status = 'VALID'
            self.last_used = event['sequence']
            return event, status, age

    def start(self):
        self.client.connect_async(self.config['mqtt_host'], self.config['mqtt_port'], keepalive=20)
        self.client.loop_start()

    def close(self):
        self.stopping = True
        self.client.disconnect()
        self.client.loop_stop()
