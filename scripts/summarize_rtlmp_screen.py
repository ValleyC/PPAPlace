#!/usr/bin/env python3
"""Summarize floorplan-only RTLMP screening DEFs by coordinate identity."""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ppaplace.data import load_chipbench_circuit
from scripts.analyze_label_fidelity import (
    POSITION_IDENTITY_TOLERANCE,
    macro_placement_sha256,
    macro_position_sha256,
    parse_macro_positions,
    tolerant_position_group_count,
)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_float(value):
    """Remove platform-level last-bit noise from reported float metrics."""
    return float(format(float(value), '.15g'))


FLOORPLAN_ERROR_PATTERNS = (
    re.compile(r'\[ERROR(?:\s|\])'),
    re.compile(r'\bcommand failed:', re.IGNORECASE),
    re.compile(r'^\s*Error:', re.IGNORECASE),
)


def floorplan_log_error_markers(text):
    """Return explicit OpenROAD/make error lines from a screen log."""
    return [
        {
            'line_number': line_number,
            'text': line,
        }
        for line_number, line in enumerate(text.splitlines(), start=1)
        if any(pattern.search(line) for pattern in FLOORPLAN_ERROR_PATTERNS)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--circuit', required=True)
    parser.add_argument('--benchmark_root', required=True)
    parser.add_argument('--screen_dir', required=True)
    args = parser.parse_args()

    benchmark_name = (
        'swerv_wrapper' if args.circuit == 'swerv' else args.circuit)
    benchmark = os.path.join(os.path.abspath(args.benchmark_root),
                             benchmark_name)
    output = os.path.abspath(args.screen_dir)
    circuit_data = load_chipbench_circuit(benchmark, use_reference=False)
    rows = []
    positions_by_config = {}
    for name in sorted(item for item in os.listdir(output)
                       if item.endswith('.def')):
        path = os.path.join(output, name)
        stem = name[:-4]
        args_path = os.path.join(output, stem + '.args')
        log_path = os.path.join(output, stem + '.floorplan.log')
        if not os.path.isfile(args_path):
            raise FileNotFoundError(args_path)
        if not os.path.isfile(log_path):
            raise FileNotFoundError(log_path)
        with open(args_path, encoding='utf-8') as stream:
            make_args = stream.read().strip().split()
        with open(log_path, encoding='utf-8', errors='replace') as stream:
            floorplan_log = stream.read()
        error_markers = floorplan_log_error_markers(floorplan_log)
        positions_by_config[stem] = parse_macro_positions(path, circuit_data)
        rows.append({
            'config': stem,
            'make_args': make_args,
            'def_bytes': os.path.getsize(path),
            'def_sha256': sha256(path),
            'floorplan_log_bytes': os.path.getsize(log_path),
            'floorplan_log_sha256': sha256(log_path),
            'floorplan_error_markers': error_markers,
            'floorplan_clean': not error_markers,
            'macro_position_sha256': macro_position_sha256(
                path, circuit_data),
            'macro_placement_sha256': macro_placement_sha256(
                path, circuit_data),
        })

    grouped = defaultdict(list)
    for row in rows:
        grouped[row['macro_placement_sha256']].append(row['config'])
    groups = [
        {
            'macro_placement_sha256': macro_hash,
            'configuration_count': len(configs),
            'configs': sorted(configs),
        }
        for macro_hash, configs in sorted(grouped.items())
    ]
    macro_mobility = {}
    for index, macro_name in enumerate(circuit_data['_macro_names']):
        values = [
            tuple(positions_by_config[row['config']][index])
            for row in rows
        ]
        xs = [value[0] for value in values]
        ys = [value[1] for value in values]
        unique_count = len(set(values))
        tolerant_unique_count = tolerant_position_group_count(values)
        macro_mobility[macro_name] = {
            'unique_position_count': unique_count,
            'unique_position_fraction': (
                unique_count / len(values) if values else 0.0),
            'tolerant_unique_position_count': tolerant_unique_count,
            'tolerant_unique_position_fraction': (
                tolerant_unique_count / len(values) if values else 0.0),
            'normalized_position_span': (
                canonical_float(math.hypot(
                    max(xs) - min(xs), max(ys) - min(ys)))
                if values else 0.0),
        }
    all_individual_macros_mobile = bool(macro_mobility) and all(
        item['tolerant_unique_position_count'] > 1
        for item in macro_mobility.values())
    minimum_individual_unique_fraction = min(
        (item['unique_position_fraction']
         for item in macro_mobility.values()),
        default=0.0)
    minimum_individual_tolerant_unique_fraction = min(
        (item['tolerant_unique_position_fraction']
         for item in macro_mobility.values()),
        default=0.0)
    minimum_individual_span = min(
        (item['normalized_position_span']
         for item in macro_mobility.values()),
        default=0.0)
    mobility_passed = (
        all_individual_macros_mobile
        and minimum_individual_tolerant_unique_fraction >= 0.25
        and minimum_individual_span >= 0.05)
    error_configs = [
        row['config'] for row in rows if not row['floorplan_clean']
    ]
    report = {
        'circuit': args.circuit,
        'candidate_count': len(rows),
        'unique_def_count': len({row['def_sha256'] for row in rows}),
        'unique_macro_position_count': len({
            row['macro_position_sha256'] for row in rows}),
        'unique_macro_placement_count': len(grouped),
        'duplicate_configuration_count': len(rows) - len(grouped),
        'fixed_coordinate_macro_count': sum(
            item['unique_position_count'] == 1
            for item in macro_mobility.values()),
        'tolerant_fixed_coordinate_macro_count': sum(
            item['tolerant_unique_position_count'] == 1
            for item in macro_mobility.values()),
        'minimum_individual_macro_unique_fraction':
            minimum_individual_unique_fraction,
        'minimum_individual_macro_tolerant_unique_fraction':
            minimum_individual_tolerant_unique_fraction,
        'minimum_individual_macro_normalized_span':
            minimum_individual_span,
        'position_identity_tolerance':
            POSITION_IDENTITY_TOLERANCE,
        'individual_macro_mobility': macro_mobility,
        'individual_macro_mobility_passed': mobility_passed,
        'floorplan_error_configuration_count': len(error_configs),
        'floorplan_error_configurations': error_configs,
        'all_floorplan_logs_clean': not error_configs,
        'passed': (
            len(rows) > 0
            and len(grouped) == len(rows)
            and len({
                row['macro_position_sha256'] for row in rows
            }) == len(rows)
            and mobility_passed
            and not error_configs),
        'placement_identity_groups': groups,
        'candidates': rows,
    }
    destination = os.path.join(output, 'screen_manifest.json')
    temporary = destination + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    os.replace(temporary, destination)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
