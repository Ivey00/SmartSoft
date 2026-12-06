"""Compact progress, compatible with Windows terminals and redirected logs."""
import sys


class Dashboard:
    def __init__(self):
        self.last_print = -10

    def update(self, row, duration, rows, valid, path, final=False):
        elapsed = row['elapsed_seconds']
        if not final and elapsed - self.last_print < (2 if sys.stdout.isatty() else 10):
            return
        self.last_print = elapsed
        def fmt(key):
            return '-' if row.get(key) is None else f'{row[key]:.1f}'
        print(f"{'FINISHED' if final else 'COLLECTING'} {elapsed:.0f}/{duration:.0f}s "
              f"remaining={max(0,duration-elapsed):.0f}s {min(100,elapsed/duration*100):.1f}% "
              f"rows={rows} valid={valid} missing_targets={rows-valid} "
              f"DHT11={fmt('temperature_c')}C RH={fmt('humidity_pct')}% "
              f"CPU={fmt('cpu_usage_pct')}%/{fmt('cpu_temperature_c')}C/"
              f"{fmt('cpu_package_power_w')}W RAM={fmt('ram_usage_pct')}% "
              f"MQTT={'UP' if row['mqtt_connected'] and row['mqtt_subscribed'] else 'DOWN'} "
              f"HTTP={row['hardware_status']} sensor={row['sensor_status']}", flush=True)
        if rows == 1 or final:
            print(f'CSV: {path}', flush=True)
