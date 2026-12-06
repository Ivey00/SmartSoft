"""Recursive LibreHardwareMonitor discovery, with persisted provenance and availability."""
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
from thermal_monitoring.configuration import load_config, PROJECT_ROOT
from thermal_monitoring.hardware_client import HardwareClient
from thermal_monitoring.sensor_mapping import discover
from thermal_monitoring.storage import write_json
from thermal_monitoring.data_validator import utc_now


def discover_sensors(node, path=''):
    """Original recursive printer entry point, now with full hardware context."""
    for s in discover(node, path):
        print(f"{s['type']:<15} | {s['name']:<25} | {str(s['raw_value']):<15} | {s['id']} | {s['path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    args = parser.parse_args()
    client = HardwareClient(load_config(args.config))
    try:
        sample = client.sample()
        report = {'generated_at': utc_now(), 'hardware_status': sample['status'], 'error': sample['error'],
                  'mapping': client.mapping, 'sensors': client.discovered,
                  'observed_values': sample['values'], 'observed_sources': sample['sources'],
                  'excluded': 'CPU Memory Power: known constant 0 W, excluded.',
                  'frequency_definition': 'Arithmetic mean of discovered CPU core clocks; excludes bus speed.',
                  'gpu_usage_definition': 'Selected named engine/core load, not whole-GPU utilization.',
                  'availability': {k:v is not None for k,v in sample['values'].items()}}
        output = PROJECT_ROOT / 'datasets/thermal_monitoring/reports/sensor_mapping.json'
        output.parent.mkdir(parents=True,exist_ok=True)
        write_json(output,report)
        for feature,value in sample['values'].items():
            spec=client.mapping[feature]
            print(f"{feature:<25} {str(value):<15} {spec['unit']:<5} source={sample['sources'][feature]} IDs={spec['sensor_ids']}")
        print(f"Discovered {len(client.discovered)} sensors. HTTP: {sample['status']}. Report: {output}")
        if sample['error']:
            print(sample['error'])
        return 0 if sample['status']=='VALID' else 1
    finally:
        client.close()


if __name__=='__main__':
    raise SystemExit(main())
