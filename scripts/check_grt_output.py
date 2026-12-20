#!/usr/bin/env python3
"""Validate completed native global-routing output before publishing its label."""
import argparse
import json
import math
from pathlib import Path


FIELDS = {
    'WNS': 'globalroute__timing__setup__ws',
    'TNS': 'globalroute__timing__setup__tns',
    'Power': 'globalroute__power__total',
    'Area': 'globalroute__design__core__area',
}


def validate_output(metrics_path, result_dir=None):
    metrics = json.loads(Path(metrics_path).read_text())
    values = {}
    for name, key in FIELDS.items():
        if key not in metrics or isinstance(metrics[key], bool):
            raise ValueError(f'Missing or invalid {name} metric')
        value = float(metrics[key])
        if not math.isfinite(value):
            raise ValueError(f'Non-finite {name} metric')
        values[name] = value
    if values['Power'] < 0 or values['Area'] <= 0:
        raise ValueError('Invalid physical power/area metric')
    for key, value in metrics.items():
        if key.endswith('flow__errors__count') and float(value) != 0:
            raise ValueError(f'Flow reports errors: {key}={value}')
    if result_dir is not None:
        for name in ('5_1_grt.odb', '5_1_grt.sdc', 'route.guide'):
            path = Path(result_dir) / name
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f'Missing completed routing output: {path}')
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metrics', type=Path)
    parser.add_argument('--result-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(validate_output(args.metrics, args.result_dir)))


if __name__ == '__main__':
    main()
