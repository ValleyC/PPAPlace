#!/usr/bin/env python3
"""Characterize routing congestion in the label-fidelity corpus.

This analysis is descriptive: it does not add a stage to Table 1 and does not
change any of its rank-correlation calculations.  It extracts the final global
routing congestion table from each preserved ``5_1_grt.log`` and the detailed
routing violation counts from ``5_2_route.json``.  Summaries are computed per
circuit because Table 1 ranks the placement variants within each circuit.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path


CIRCUITS = [
    'bp_be', 'bp_fe', 'bp_be12', 'isa_npu', 'swerv',
    'vga_lcd', 'ethernet', 'dft68', 'mor1kx', 'ariane133',
]
EXPECTED_CONFIGS = [
    'wt_default', 'wt_wl_1', 'wt_wl_3', 'wt_wl_lo', 'wt_wl_30',
    'wt_wl_300', 'wt_wl_hi', 'wt_bound_hi', 'wt_bound_lo',
    'wt_outline_hi', 'wt_outline_lo', 'wt_dead_hi', 'wt_dead_lo',
    'wt_area_wl', 'wt_wl_bound', 'wt_compact', 'wt_spread',
    'wt_wl_notch', 'wt_bound_outline', 'wt_all_lo',
]

TABLE_ROW = re.compile(
    r'^\s*(metal\d+|Total)\s+(\d+)\s+(\d+)\s+([0-9.]+)%'
    r'\s+(\d+)\s*/\s*(\d+)\s*/\s*(\d+)\s*$'
)
INFO_PATTERNS = {
    'grt_final_vias': re.compile(r'Final number of vias:\s*(\d+)'),
    'grt_final_usage_3d': re.compile(r'Final usage 3D:\s*(\d+)'),
    'grt_wirelength_um': re.compile(r'Total wirelength:\s*(\d+)\s+um'),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def last_integer(pattern, text):
    values = pattern.findall(text)
    return int(values[-1]) if values else None


def parse_grt_log(path):
    text = path.read_text(errors='replace')
    marker = 'Final congestion report:'
    start = text.rfind(marker)
    if start < 0:
        raise ValueError(f'no final congestion report in {path}')

    layers = []
    total = None
    for line in text[start:].splitlines()[1:]:
        match = TABLE_ROW.match(line)
        if not match:
            if total is not None:
                break
            continue
        name, resource, demand, usage, max_h, max_v, overflow = match.groups()
        row = {
            'layer': name,
            'resource': int(resource),
            'demand': int(demand),
            'usage_pct': float(usage),
            'max_h': int(max_h),
            'max_v': int(max_v),
            'overflow': int(overflow),
        }
        if name == 'Total':
            total = row
        else:
            layers.append(row)
    if total is None or not layers:
        raise ValueError(f'incomplete final congestion report in {path}')

    routable_layers = [row for row in layers if row['resource'] > 0]
    peak = max(routable_layers, key=lambda row: row['usage_pct'])
    result = {
        'grt_total_resource': total['resource'],
        'grt_total_demand': total['demand'],
        'grt_total_usage_pct': total['usage_pct'],
        'grt_max_h': total['max_h'],
        'grt_max_v': total['max_v'],
        'grt_total_overflow': total['overflow'],
        'grt_overflow_per_million_demand': (
            total['overflow'] * 1_000_000.0 / total['demand']
            if total['demand'] else 0.0
        ),
        'grt_peak_layer': peak['layer'],
        'grt_peak_layer_usage_pct': peak['usage_pct'],
        'grt_overflow_layer_count': sum(row['overflow'] > 0 for row in layers),
        'grt_congestion_warning': int(
            'Global routing finished with congestion' in text[start:]
        ),
        'grt_missing_route_warning_count': text[start:].count(
            '[WARNING GRT-0026]'
        ),
    }
    for name, pattern in INFO_PATTERNS.items():
        result[name] = last_integer(pattern, text)
    return result


def parse_drt_json(path):
    data = json.loads(path.read_text())
    prefix = 'detailedroute__route__drc_errors__iter:'
    iterations = sorted(
        int(key[len(prefix):]) for key in data if key.startswith(prefix)
    )
    nets = data.get('detailedroute__route__net')
    final_drc = data.get('detailedroute__route__drc_errors')
    if not iterations or nets is None or final_drc is None:
        raise ValueError(f'incomplete detailed-route metrics in {path}')
    return {
        'drt_iteration_count': len(iterations),
        'drt_last_iteration': max(iterations),
        'drt_initial_drc': data[prefix + str(min(iterations))],
        'drt_final_drc': final_drc,
        'drt_final_drc_per_1000_nets': final_drc * 1000.0 / nets,
        'drt_wirelength': data.get('detailedroute__route__wirelength'),
        'drt_vias': data.get('detailedroute__route__vias'),
        'drt_nets': nets,
    }


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lo = math.floor(position)
    hi = math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def describe(values, prefix):
    values = [float(value) for value in values]
    return {
        f'{prefix}_min': min(values),
        f'{prefix}_max': max(values),
        f'{prefix}_range': max(values) - min(values),
        f'{prefix}_median': percentile(values, 0.5),
        f'{prefix}_p10': percentile(values, 0.1),
        f'{prefix}_p90': percentile(values, 0.9),
        f'{prefix}_unique': len(set(values)),
    }


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact_root', required=True, type=Path)
    parser.add_argument('--output_dir', required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    placements = []
    missing = []
    parse_errors = []
    for circuit in CIRCUITS:
        for config in EXPECTED_CONFIGS:
            directory = args.artifact_root / circuit / config
            manifest_path = directory / 'manifest.json'
            if not manifest_path.is_file():
                missing.append(f'{circuit}/{config}')
                continue
            try:
                manifest = json.loads(manifest_path.read_text())
                if manifest.get('status') != 'success':
                    raise ValueError('manifest status is not success')
                grt_path = directory / 'logs' / '5_1_grt.log'
                drt_path = directory / 'stages' / '5_2_route.json'
                grt = parse_grt_log(grt_path)
                drt = parse_drt_json(drt_path)
                placements.append({
                    'circuit': circuit,
                    'config': config,
                    'completed_at': manifest.get('completed_at'),
                    **grt,
                    **drt,
                    'manifest_sha256': sha256(manifest_path),
                    'grt_log_sha256': sha256(grt_path),
                    'drt_json_sha256': sha256(drt_path),
                })
            except Exception as exc:
                parse_errors.append({'placement': f'{circuit}/{config}',
                                     'error': str(exc)})

    metric_names = [
        'grt_total_usage_pct', 'grt_peak_layer_usage_pct',
        'grt_total_overflow', 'grt_overflow_per_million_demand',
        'drt_initial_drc', 'drt_final_drc',
        'drt_final_drc_per_1000_nets',
    ]
    grouped = defaultdict(list)
    for row in placements:
        grouped[row['circuit']].append(row)
    circuits = []
    for circuit in CIRCUITS:
        rows = grouped[circuit]
        if not rows:
            continue
        summary = {
            'circuit': circuit,
            'placement_count': len(rows),
            'grt_nonzero_overflow_count': sum(
                row['grt_total_overflow'] > 0 for row in rows
            ),
            'grt_congestion_warning_count': sum(
                row['grt_congestion_warning'] for row in rows
            ),
            'grt_peak_usage_ge_80pct_count': sum(
                row['grt_peak_layer_usage_pct'] >= 80.0 for row in rows
            ),
        }
        for metric in metric_names:
            summary.update(describe([row[metric] for row in rows], metric))
        circuits.append(summary)

    expected = len(CIRCUITS) * len(EXPECTED_CONFIGS)
    summary = {
        'purpose': (
            'Descriptive congestion characterization of the placements '
            'supporting Table 1; no correlation values are recomputed.'
        ),
        'artifact_root': str(args.artifact_root),
        'expected_placements': expected,
        'parsed_placements': len(placements),
        'complete': len(placements) == expected and not missing and not parse_errors,
        'missing': missing,
        'parse_errors': parse_errors,
        'all_parsed_have_grt_and_drt_metrics': (
            len(placements) > 0 and not parse_errors
        ),
        'dataset_counts': {
            'grt_nonzero_overflow': sum(
                row['grt_total_overflow'] > 0 for row in placements
            ),
            'grt_congestion_warning': sum(
                row['grt_congestion_warning'] for row in placements
            ),
            'grt_peak_usage_ge_80pct': sum(
                row['grt_peak_layer_usage_pct'] >= 80.0 for row in placements
            ),
            'drt_final_drc_nonzero': sum(
                row['drt_final_drc'] > 0 for row in placements
            ),
        },
        'per_circuit': circuits,
    }
    write_csv(args.output_dir / 'per_placement_congestion.csv', placements)
    write_csv(args.output_dir / 'per_circuit_congestion_summary.csv', circuits)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n'
    )
    output_hashes = {}
    for name in ['per_placement_congestion.csv',
                 'per_circuit_congestion_summary.csv', 'summary.json']:
        path = args.output_dir / name
        output_hashes[name] = {'sha256': sha256(path), 'bytes': path.stat().st_size}
    (args.output_dir / 'analysis_manifest.json').write_text(json.dumps({
        'analysis_script': str(Path(__file__).resolve()),
        'analysis_script_sha256': sha256(Path(__file__).resolve()),
        'inputs': {'artifact_root': str(args.artifact_root)},
        'outputs': output_hashes,
    }, indent=2, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not parse_errors else 1


if __name__ == '__main__':
    raise SystemExit(main())
