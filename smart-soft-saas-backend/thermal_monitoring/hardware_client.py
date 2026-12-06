"""Bounded HTTP acquisition with independent, explicitly attributed OS fallbacks."""
import requests
import psutil
import time
from app_environment import require_local_hardware
from .data_validator import number, utc_now
from .sensor_mapping import FEATURES, discover, build_mapping, extract


class HardwareClient:
    def __init__(self, config):
        require_local_hardware()
        self.config = config
        self.session = requests.Session()
        self.mapping = build_mapping([])
        self.discovered = []
        self.http_failures = 0
        self.interruptions = 0
        self.connected = False
        psutil.cpu_percent(None)  # Prime; never use the first meaningless zero.

    def sample(self):
        request_start = time.monotonic()
        started_at = utc_now()
        values = dict.fromkeys(FEATURES)
        sources = dict.fromkeys(FEATURES)
        issues, raw, error = {}, [], None
        try:
            response = self.session.get(self.config['hardware_url'], timeout=self.config['http_timeout_seconds'])
            response.raise_for_status()
            raw = discover(response.json())
            if not raw:
                raise ValueError('Hardware tree contains no sensors')
            self.discovered = raw
            self.mapping = build_mapping(raw)
            values, sources, issues = extract(raw, self.mapping)
            self.connected = True
        except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
            self.http_failures += 1
            if self.connected:
                self.interruptions += 1
            self.connected = False
            error = f'{type(exc).__name__}: {exc}'
        for feature, getter, source in [
            ('cpu_usage_pct', lambda: psutil.cpu_percent(None), 'psutil.cpu_percent'),
            ('ram_usage_pct', lambda: psutil.virtual_memory().percent, 'psutil.virtual_memory'),
            ('cpu_frequency_mhz', lambda: getattr(psutil.cpu_freq(), 'current', None), 'psutil.cpu_freq'),
        ]:
            if values[feature] is None:
                try:
                    values[feature] = number(getter(), *FEATURES[feature][1:])
                    sources[feature] = source if values[feature] is not None else None
                except (OSError, RuntimeError, AttributeError, NotImplementedError):
                    issues[feature] = 'PSUTIL_UNAVAILABLE'
        return {'values': values, 'sources': sources, 'issues': issues, 'raw': raw,
                'started_at': started_at, 'sampled_at': utc_now(),
                'duration_ms': (time.monotonic()-request_start)*1000,
                'status': 'VALID' if self.connected else 'DISCONNECTED', 'error': error}

    def close(self):
        self.session.close()
