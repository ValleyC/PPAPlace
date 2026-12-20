#!/usr/bin/env python3
"""Find manuscript-compliant SweRV fidelity-screen repair pairs."""

import argparse
import datetime
import hashlib
import itertools
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ppaplace.data import load_chipbench_circuit
from scripts.analyze_label_fidelity import (
    POSITION_IDENTITY_TOLERANCE,
    macro_placement_sha256,
    macro_position_sha256,
    parse_macro_positions,
    tolerant_position_group_count,
)
from scripts.audit_live_training_labels import (
    tolerance_aware_duplicate_placements,
)
from scripts.audit_candidate_position_tolerance import (
    tolerant_placement_groups,
)


ALLOWED_WEIGHT_KEYS = {
    'RTLMP_AREA_WT',
    'RTLMP_WIRELENGTH_WT',
    'RTLMP_BOUNDARY_WT',
    'RTLMP_OUTLINE_WT',
    'RTLMP_NOTCH_WT',
    'RTLMP_DEAD_SPACE',
}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_args(path):
    values = path.read_text(encoding='utf-8').split()
    keys = []
    errors = []
    for value in values:
        if '=' not in value:
            errors.append(f'missing equals sign: {value}')
            continue
        key, number = value.split('=', 1)
        keys.append(key)
        if key not in ALLOWED_WEIGHT_KEYS:
            errors.append(f'non-weight argument: {key}')
        try:
            float(number)
        except ValueError:
            errors.append(f'non-numeric value: {value}')
    if len(keys) != len(set(keys)):
        errors.append('duplicate weight key')
    return values, errors


def minimum_distance(position, placements, macro_index):
    return min(
        math.dist(position[macro_index], other[macro_index])
        for other in placements)


def mobility_passes(placements, macro_names):
    rows = {}
    for index, name in enumerate(macro_names):
        values = [tuple(placement[index]) for placement in placements]
        xs = [value[0] for value in values]
        ys = [value[1] for value in values]
        tolerant_count = tolerant_position_group_count(values)
        rows[name] = {
            'tolerant_unique_position_count': tolerant_count,
            'tolerant_unique_position_fraction':
                tolerant_count / len(values),
            'normalized_position_span': math.hypot(
                max(xs) - min(xs), max(ys) - min(ys)),
        }
    return (
        all(row['tolerant_unique_position_count'] > 1
            for row in rows.values())
        and min(row['tolerant_unique_position_fraction']
                for row in rows.values()) >= 0.25
        and min(row['normalized_position_span']
                for row in rows.values()) >= 0.05
    ), rows


def configuration_class_counts(argument_vectors):
    counts = {
        'default': 0,
        'single_parameter': 0,
        'multi_parameter': 0,
    }
    for values in argument_vectors:
        if len(values) == 0:
            counts['default'] += 1
        elif len(values) == 1:
            counts['single_parameter'] += 1
        else:
            counts['multi_parameter'] += 1
    return counts


def select_macro_positions(probe_ids, positions_by_id, macro_indices):
    """Return hashable position tuples for a selected macro subset."""
    return [
        [
            tuple(
                float(value)
                for value in positions_by_id[probe_id][macro_index]
            )
            for macro_index in macro_indices
        ]
        for probe_id in probe_ids
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark_root', required=True)
    parser.add_argument('--screen_root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    benchmark = os.path.join(
        os.path.abspath(os.path.expanduser(args.benchmark_root)),
        'swerv_wrapper')
    screen_root = Path(args.screen_root).expanduser().resolve()
    production = screen_root / 'swerv_production20'
    with open(production / 'screen_manifest.json',
              encoding='utf-8') as stream:
        production_manifest = json.load(stream)
    circuit_data = load_chipbench_circuit(
        benchmark, use_reference=False)
    macro_names = list(circuit_data['_macro_names'])
    macro_index = {
        name: index for index, name in enumerate(macro_names)
    }
    production_positions = {
        path.stem: parse_macro_positions(str(path), circuit_data)
        for path in sorted(production.glob('*.def'))
    }
    production_arguments = {
        row['config']: row['make_args']
        for row in production_manifest['candidates']
    }
    required_configuration_classes = {
        'default': 1,
        'single_parameter': 12,
        'multi_parameter': 7,
    }
    if configuration_class_counts(
            production_arguments.values()) != required_configuration_classes:
        raise ValueError(
            'production screen does not have the manuscript 1/12/7 '
            'configuration composition')
    weak_macros = [
        name
        for name, row in
        production_manifest['individual_macro_mobility'].items()
        if row['tolerant_unique_position_fraction'] < 0.25
    ]

    probes = []
    probe_positions = {}
    for directory in sorted(screen_root.glob(
            'swerv_diversity_probe_*')):
        for def_path in sorted(directory.glob('*.def')):
            args_path = def_path.with_suffix('.args')
            if not args_path.is_file():
                probes.append({
                    'probe': f'{directory.name}/{def_path.stem}',
                    'compliant_weight_only': False,
                    'errors': ['missing .args file'],
                })
                continue
            make_args, errors = load_args(args_path)
            positions = parse_macro_positions(
                str(def_path), circuit_data)
            probe_id = f'{directory.name}/{def_path.stem}'
            probe_positions[probe_id] = positions
            distances = {
                name: minimum_distance(
                    positions,
                    list(production_positions.values()),
                    macro_index[name])
                for name in weak_macros
            }
            probes.append({
                'probe': probe_id,
                'def_path': str(def_path),
                'def_sha256': file_sha256(def_path),
                'macro_position_sha256': macro_position_sha256(
                    str(def_path), circuit_data),
                'macro_placement_sha256': macro_placement_sha256(
                    str(def_path), circuit_data),
                'make_args': make_args,
                'compliant_weight_only': not errors,
                'errors': errors,
                'weak_macro_minimum_distances': distances,
                'all_weak_macros_new': (
                    not errors
                    and all(value > POSITION_IDENTITY_TOLERANCE
                            for value in distances.values())),
            })

    viable = [
        row for row in probes
        if row.get('all_weak_macros_new') is True
    ]
    compliant = [
        row for row in probes
        if row.get('compliant_weight_only') is True
    ]
    compliant_ids = [row['probe'] for row in compliant]
    weak_macro_indices = [
        macro_index[name] for name in weak_macros
    ]
    compliant_weak_positions = select_macro_positions(
        compliant_ids, probe_positions, weak_macro_indices)
    (
        weak_macro_position_group_count,
        weak_macro_position_duplicate_groups,
    ) = tolerant_placement_groups(
        compliant_ids,
        compliant_weak_positions,
        POSITION_IDENTITY_TOLERANCE,
    )
    viable_ids = [row['probe'] for row in viable]
    viable_weak_positions = select_macro_positions(
        viable_ids, probe_positions, weak_macro_indices)
    (
        all_weak_new_position_group_count,
        all_weak_new_position_duplicate_groups,
    ) = tolerant_placement_groups(
        viable_ids,
        viable_weak_positions,
        POSITION_IDENTITY_TOLERANCE,
    )
    viable_pair_diagnostics = []
    viable_pair_by_ids = {}
    for left, right in itertools.combinations(viable, 2):
        candidate_ids = [left['probe'], right['probe']]
        candidate_positions = [
            probe_positions[candidate_id]
            for candidate_id in candidate_ids
        ]
        weak_macro_pair_distances = {
            name: math.dist(
                candidate_positions[0][macro_index[name]],
                candidate_positions[1][macro_index[name]])
            for name in weak_macros
        }
        diagnostic = {
            'replacement_probes': candidate_ids,
            'weak_macro_pair_distances': weak_macro_pair_distances,
            'all_weak_macros_mutually_new': all(
                value > POSITION_IDENTITY_TOLERANCE
                for value in weak_macro_pair_distances.values()),
            'whole_placement_near_duplicate': bool(
                tolerance_aware_duplicate_placements(
                    candidate_ids, candidate_positions)),
        }
        viable_pair_diagnostics.append(diagnostic)
        viable_pair_by_ids[tuple(candidate_ids)] = diagnostic
    feasible = []
    production_ids = sorted(production_positions)
    for left, right in itertools.combinations(viable, 2):
        candidate_ids = [left['probe'], right['probe']]
        candidate_positions = [
            probe_positions[candidate_id]
            for candidate_id in candidate_ids
        ]
        pair_diagnostic = viable_pair_by_ids[tuple(candidate_ids)]
        if (
            pair_diagnostic['whole_placement_near_duplicate']
            or not pair_diagnostic['all_weak_macros_mutually_new']
        ):
            continue
        for second_removal in production_ids:
            if second_removal == 'wt_wl_notch':
                continue
            removals = {'wt_wl_notch', second_removal}
            new_argument_vectors = [
                values
                for config, values in production_arguments.items()
                if config not in removals
            ] + [left['make_args'], right['make_args']]
            class_counts = configuration_class_counts(
                new_argument_vectors)
            if class_counts != required_configuration_classes:
                continue
            retained = [
                (config, positions)
                for config, positions in production_positions.items()
                if config not in removals
            ]
            new_ids = (
                [config for config, _ in retained] + candidate_ids)
            new_positions = (
                [positions for _, positions in retained]
                + candidate_positions)
            if tolerance_aware_duplicate_placements(
                    new_ids, new_positions):
                continue
            position_hashes = [
                row['macro_position_sha256']
                for row in production_manifest['candidates']
                if row['config'] not in removals
            ] + [
                left['macro_position_sha256'],
                right['macro_position_sha256'],
            ]
            placement_hashes = [
                row['macro_placement_sha256']
                for row in production_manifest['candidates']
                if row['config'] not in removals
            ] + [
                left['macro_placement_sha256'],
                right['macro_placement_sha256'],
            ]
            if (
                len(set(position_hashes)) != 20
                or len(set(placement_hashes)) != 20
            ):
                continue
            passed, rows = mobility_passes(
                new_positions, macro_names)
            if not passed:
                continue
            feasible.append({
                'remove_configs': sorted(removals),
                'replacement_probes': candidate_ids,
                'configuration_class_counts': class_counts,
                'minimum_individual_macro_tolerant_unique_fraction':
                    min(row['tolerant_unique_position_fraction']
                        for row in rows.values()),
                'minimum_individual_macro_normalized_span':
                    min(row['normalized_position_span']
                        for row in rows.values()),
                'weak_macro_tolerant_unique_counts': {
                    name:
                        rows[name]['tolerant_unique_position_count']
                    for name in weak_macros
                },
            })

    report = {
        'generated_at_utc': datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        'benchmark': benchmark,
        'screen_root': str(screen_root),
        'production_manifest_sha256': file_sha256(
            production / 'screen_manifest.json'),
        'position_identity_tolerance':
            POSITION_IDENTITY_TOLERANCE,
        'allowed_weight_keys': sorted(ALLOWED_WEIGHT_KEYS),
        'required_configuration_class_counts':
            required_configuration_classes,
        'weak_macros': weak_macros,
        'probe_count': len(probes),
        'compliant_probe_count': sum(
            row.get('compliant_weight_only') is True
            for row in probes),
        'all_weak_macros_new_probe_count': len(viable),
        'weak_macro_position_group_count':
            weak_macro_position_group_count,
        'weak_macro_position_duplicate_groups':
            weak_macro_position_duplicate_groups,
        'all_weak_new_position_group_count':
            all_weak_new_position_group_count,
        'all_weak_new_position_duplicate_groups':
            all_weak_new_position_duplicate_groups,
        'mutually_weak_macro_distinct_probe_pair_count': sum(
            row['all_weak_macros_mutually_new']
            and not row['whole_placement_near_duplicate']
            for row in viable_pair_diagnostics),
        'feasible_repair_count': len(feasible),
        'probes': probes,
        'viable_probe_pair_diagnostics': viable_pair_diagnostics,
        'feasible_repairs': feasible,
        'repair_ready': bool(feasible),
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(f'{output}.tmp.{os.getpid()}')
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + '\n',
        encoding='utf-8')
    os.replace(temporary, output)
    print(json.dumps({
        'output': str(output),
        'probe_count': report['probe_count'],
        'compliant_probe_count': report['compliant_probe_count'],
        'all_weak_macros_new_probe_count':
            report['all_weak_macros_new_probe_count'],
        'weak_macro_position_group_count':
            report['weak_macro_position_group_count'],
        'all_weak_new_position_group_count':
            report['all_weak_new_position_group_count'],
        'mutually_weak_macro_distinct_probe_pair_count':
            report['mutually_weak_macro_distinct_probe_pair_count'],
        'feasible_repair_count':
            report['feasible_repair_count'],
        'repair_ready': report['repair_ready'],
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
