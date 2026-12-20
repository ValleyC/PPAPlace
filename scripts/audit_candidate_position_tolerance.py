#!/usr/bin/env python3
"""Tolerance-aware anti-collapse audit for DREAMPlace candidate metadata."""

import argparse
import datetime
import itertools
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ppaplace.data import load_chipbench_circuit
from scripts.analyze_label_fidelity import (
    POSITION_IDENTITY_TOLERANCE,
    tolerant_position_group_count,
)


DEFAULT_CIRCUITS = [
    'bp_fe', 'bp_be12', 'isa_npu', 'bp_multi', 'or1200',
    'swerv_wrapper43', 'vga_lcd', 'ethernet', 'dft68', 'mor1kx',
]


def tolerant_placement_groups(config_ids, placements, tolerance):
    """Group placements when every corresponding macro is near-identical."""
    if not placements:
        return 0, []
    parent = list(range(len(placements)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left, right):
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    # Use the most exactly diverse macro as an anchor. Any near-identical
    # whole placement must first be near-identical at this macro.
    macro_count = len(placements[0])
    anchor = max(
        range(macro_count),
        key=lambda index: len({
            placement[index] for placement in placements
        }))
    cells = defaultdict(list)
    for index, placement in enumerate(placements):
        point = placement[anchor]
        cell = tuple(math.floor(value / tolerance) for value in point)
        for offsets in itertools.product((-1, 0, 1), repeat=len(point)):
            neighbor = tuple(
                coordinate + offset
                for coordinate, offset in zip(cell, offsets))
            for other in cells.get(neighbor, []):
                if (
                    math.dist(point, placements[other][anchor]) <= tolerance
                    and all(
                        math.dist(left, right) <= tolerance
                        for left, right in zip(
                            placement, placements[other]))
                ):
                    union(index, other)
        cells[cell].append(index)

    groups = defaultdict(list)
    for index, config_id in enumerate(config_ids):
        groups[find(index)].append(config_id)
    duplicates = [
        sorted(group) for group in groups.values() if len(group) > 1
    ]
    return len(groups), sorted(duplicates)


def audit_circuit(root, benchmark_root, circuit, tolerance):
    circuit_dir = os.path.join(root, circuit)
    with open(os.path.join(circuit_dir, 'diversity_report.json'),
              encoding='utf-8') as stream:
        source = json.load(stream)
    circuit_data = load_chipbench_circuit(
        os.path.join(benchmark_root, circuit), use_reference=False)
    macro_names = list(circuit_data['_macro_names'])
    x_min, y_min, x_max, y_max = circuit_data['_norm_bbox']
    x_span = x_max - x_min
    y_span = y_max - y_min
    if x_span <= 0 or y_span <= 0:
        raise ValueError(f'{circuit}: invalid normalization bounds')

    samples = sorted(source.get('samples', []),
                     key=lambda row: row.get('config_id', ''))
    config_ids = []
    placements = []
    for sample in samples:
        positions = sample.get('macro_positions_xy')
        if not isinstance(positions, dict) or set(positions) != set(
                macro_names):
            raise ValueError(
                f"{circuit}/{sample.get('config_id')}: "
                'invalid macro_positions_xy')
        config_ids.append(sample['config_id'])
        placements.append([
            (
                2.0 * (float(positions[name][0]) - x_min) / x_span - 1.0,
                2.0 * (float(positions[name][1]) - y_min) / y_span - 1.0,
            )
            for name in macro_names
        ])

    mobility = {}
    for macro_index, macro_name in enumerate(macro_names):
        values = [
            placement[macro_index] for placement in placements
        ]
        tolerant_count = tolerant_position_group_count(
            values, tolerance=tolerance)
        xs = [value[0] for value in values]
        ys = [value[1] for value in values]
        mobility[macro_name] = {
            'exact_unique_position_count': len(set(values)),
            'exact_unique_position_fraction': (
                len(set(values)) / len(values) if values else 0.0),
            'tolerant_unique_position_count': tolerant_count,
            'tolerant_unique_position_fraction': (
                tolerant_count / len(values) if values else 0.0),
            'normalized_position_span': (
                math.hypot(max(xs) - min(xs), max(ys) - min(ys))
                if values else 0.0),
        }

    tolerant_group_count, duplicate_groups = tolerant_placement_groups(
        config_ids, placements, tolerance)
    sample_count = len(samples)
    exact_model_input_count = len({
        tuple(value for position in placement for value in position)
        for placement in placements
    })
    minimum_tolerant_fraction = min(
        (row['tolerant_unique_position_fraction']
         for row in mobility.values()),
        default=0.0)
    minimum_span = min(
        (row['normalized_position_span'] for row in mobility.values()),
        default=0.0)
    checks = {
        'source_diversity_report_passed': source.get('passed') is True,
        'exactly_1000_candidates': sample_count == 1000,
        'exactly_1000_unique_full_placements':
            source.get('unique_all_component_placements') == 1000,
        'exactly_1000_unique_hyperparameter_sets':
            source.get('unique_hyperparameter_sets') == 1000,
        'no_exact_coordinate_fixed_macros': all(
            row['exact_unique_position_count'] > 1
            for row in mobility.values()),
        'no_tolerance_aware_coordinate_fixed_macros': all(
            row['tolerant_unique_position_count'] > 1
            for row in mobility.values()),
        'per_macro_tolerant_unique_fraction_at_least_0p25':
            minimum_tolerant_fraction >= 0.25,
        'per_macro_normalized_span_at_least_0p05':
            minimum_span >= 0.05,
        'tolerance_aware_model_input_unique_fraction_at_least_0p95': (
            tolerant_group_count / sample_count >= 0.95
            if sample_count else False),
    }
    return {
        'circuit': circuit,
        'candidate_count': sample_count,
        'macro_count': len(macro_names),
        'exact_model_input_unique_count': exact_model_input_count,
        'tolerance_aware_model_input_group_count': tolerant_group_count,
        'tolerance_aware_model_input_unique_fraction': (
            tolerant_group_count / sample_count if sample_count else 0.0),
        'tolerance_aware_duplicate_model_input_groups': duplicate_groups,
        'exact_fixed_coordinate_macro_count': sum(
            row['exact_unique_position_count'] == 1
            for row in mobility.values()),
        'tolerance_aware_fixed_coordinate_macro_count': sum(
            row['tolerant_unique_position_count'] == 1
            for row in mobility.values()),
        'minimum_individual_macro_tolerant_unique_fraction':
            minimum_tolerant_fraction,
        'minimum_individual_macro_normalized_span': minimum_span,
        'checks': checks,
        'passed': all(checks.values()),
        'individual_macro_mobility': mobility,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--benchmark_root', required=True)
    parser.add_argument('--circuits', nargs='+', default=DEFAULT_CIRCUITS)
    parser.add_argument('--tolerance', type=float,
                        default=POSITION_IDENTITY_TOLERANCE)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.tolerance <= 0:
        parser.error('--tolerance must be positive')

    root = os.path.abspath(os.path.expanduser(args.root))
    benchmark_root = os.path.abspath(
        os.path.expanduser(args.benchmark_root))
    circuits = {
        circuit: audit_circuit(
            root, benchmark_root, circuit, args.tolerance)
        for circuit in args.circuits
    }
    checks = {
        'all_circuits_passed': all(
            row['passed'] for row in circuits.values()),
        'exactly_10_circuits': len(circuits) == 10,
        'exactly_10000_candidates': sum(
            row['candidate_count'] for row in circuits.values()) == 10000,
        'zero_tolerance_aware_fixed_coordinate_macros': sum(
            row['tolerance_aware_fixed_coordinate_macro_count']
            for row in circuits.values()) == 0,
    }
    report = {
        'generated_at_utc': datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        'root': root,
        'benchmark_root': benchmark_root,
        'position_identity_tolerance': args.tolerance,
        'candidate_count': sum(
            row['candidate_count'] for row in circuits.values()),
        'macro_count': sum(
            row['macro_count'] for row in circuits.values()),
        'circuits': circuits,
        'checks': checks,
        'passed': all(checks.values()),
    }
    output = os.path.abspath(os.path.expanduser(args.output))
    temporary = f'{output}.tmp.{os.getpid()}'
    with open(temporary, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, output)
    print(json.dumps({
        'output': output,
        'candidate_count': report['candidate_count'],
        'macro_count': report['macro_count'],
        'checks': checks,
        'circuits': {
            circuit: {
                'passed': row['passed'],
                'tolerance_aware_model_input_group_count':
                    row['tolerance_aware_model_input_group_count'],
                'minimum_individual_macro_tolerant_unique_fraction':
                    row[
                        'minimum_individual_macro_tolerant_unique_fraction'],
            }
            for circuit, row in circuits.items()
        },
        'passed': report['passed'],
    }, indent=2, sort_keys=True))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
