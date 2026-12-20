#!/usr/bin/env python3
"""Verify that DREAMPlace generated genuinely different placements.

The check hashes parsed component coordinates rather than raw DEF bytes, so
comments, timestamps, or formatting cannot masquerade as placement diversity.
It separately reports macro-coordinate and all-component-coordinate signatures.
"""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor

sys_path = os.path.join(os.path.dirname(__file__), '..')
import sys
sys.path.insert(0, sys_path)

from ppaplace.data import load_chipbench_circuit


COMPONENT_ONE_LINE = re.compile(
    r'^\s*-\s+(\S+)\s+\S+\s+\+\s+(PLACED|FIXED)\s+'
    r'\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\S+)')
COMPONENT_START = re.compile(r'^\s*-\s+(\S+)\s+\S+')
COMPONENT_PLACEMENT = re.compile(
    r'^\s*\+\s+(PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\S+)')
COMPONENT_COUNT = re.compile(r'^COMPONENTS\s+(\d+)\s*;')
VALID_ORIENTATIONS = {'N', 'S', 'E', 'W', 'FN', 'FS', 'FE', 'FW'}
ROTATED_ORIENTATIONS = {'E', 'W', 'FE', 'FW'}


def config_index(name):
    match = re.search(r'cfg_(\d+)', name)
    return int(match.group(1)) if match else 10**9


@contextmanager
def open_def_text(path, validate_archive_frame=True):
    if not path.endswith('.zst'):
        with open(path, encoding='utf-8', errors='replace') as stream:
            yield stream
        return
    process = subprocess.Popen(
        ['zstd', '-q', '-d', '-c', '--', path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding='utf-8', errors='replace')
    try:
        yield process.stdout
    finally:
        if process.stdout is not None:
            if validate_archive_frame:
                # Coordinate parsing intentionally stops at END COMPONENTS.
                # Drain the remaining decompressed text so zstd validates the
                # complete frame instead of receiving an early close.
                for _ in process.stdout:
                    pass
            process.stdout.close()
        if validate_archive_frame:
            stderr = (
                process.stderr.read() if process.stderr is not None else '')
            return_code = process.wait()
            if return_code:
                raise RuntimeError(
                    f'zstd failed for {path} (exit={return_code}): {stderr}')
        else:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if process.stderr is not None:
                process.stderr.close()


def parse_component_names(path):
    """Return the declared and observed component identities in a DEF."""
    declared_count = None
    names = []
    in_components = False
    with open_def_text(path) as stream:
        for line in stream:
            count_match = COMPONENT_COUNT.match(line)
            if count_match:
                declared_count = int(count_match.group(1))
                in_components = True
                continue
            if in_components and line.startswith('END COMPONENTS'):
                break
            if not in_components:
                continue
            start = COMPONENT_START.match(line)
            if start:
                names.append(start.group(1))
    if declared_count is None:
        raise ValueError(f'No COMPONENTS declaration parsed from {path}')
    if len(names) != declared_count:
        raise ValueError(
            f'{path}: declared {declared_count} components but parsed '
            f'{len(names)} identities')
    if len(set(names)) != len(names):
        raise ValueError(f'{path}: duplicate component identities')
    return declared_count, set(names)


def parse_coordinate_signatures(path, macro_names,
                                expected_component_names=None,
                                validate_archive_frame=True):
    all_hash = hashlib.sha256()
    macro_hash = hashlib.sha256()
    macro_position_hash = hashlib.sha256()
    macro_positions = {}
    component_names = set()
    component_status_counts = {'PLACED': 0, 'FIXED': 0}
    invalid_orientations = set()
    component_count = 0
    declared_component_count = None
    in_components = False
    current_name = None

    def record_component(name, status, x_text, y_text, orientation):
        nonlocal component_count
        if name in component_names:
            raise ValueError(f'{path}: duplicate placement for {name}')
        x, y = int(x_text), int(y_text)
        record = f'{name}\0{x}\0{y}\0{orientation}\n'.encode()
        all_hash.update(record)
        component_count += 1
        component_names.add(name)
        component_status_counts[status] += 1
        if orientation not in VALID_ORIENTATIONS:
            invalid_orientations.add(orientation)
        if name in macro_names:
            macro_hash.update(record)
            macro_position_hash.update(
                f'{name}\0{x}\0{y}\n'.encode())
            macro_positions[name] = (x, y, orientation, status)

    with open_def_text(
            path, validate_archive_frame=validate_archive_frame) as stream:
        for line in stream:
            count_match = COMPONENT_COUNT.match(line)
            if count_match:
                declared_component_count = int(count_match.group(1))
                in_components = True
                continue
            if in_components and line.startswith('END COMPONENTS'):
                break
            if not in_components:
                continue
            one_line = COMPONENT_ONE_LINE.match(line)
            if one_line:
                name, status, x_text, y_text, orientation = one_line.groups()
                record_component(name, status, x_text, y_text, orientation)
                current_name = None
                continue
            start = COMPONENT_START.match(line)
            if start:
                current_name = start.group(1)
                continue
            placement = COMPONENT_PLACEMENT.match(line)
            if current_name is not None and placement:
                status, x_text, y_text, orientation = placement.groups()
                record_component(current_name, status, x_text, y_text,
                                 orientation)
                current_name = None
    if component_count == 0:
        raise ValueError(f'No placed components parsed from {path}')
    if declared_component_count != component_count:
        raise ValueError(
            f'{path}: declared {declared_component_count} components but '
            f'parsed {component_count} placed/fixed records')
    if (expected_component_names is not None
            and component_names != expected_component_names):
        missing = sorted(expected_component_names - component_names)
        unexpected = sorted(component_names - expected_component_names)
        raise ValueError(
            f'{path}: component identity mismatch; missing={missing[:5]}, '
            f'unexpected={unexpected[:5]}')
    if len(macro_positions) != len(macro_names):
        missing = sorted(macro_names - set(macro_positions))
        raise ValueError(
            f'{path}: parsed {len(macro_positions)}/{len(macro_names)} macros; '
            f'first missing names: {missing[:5]}')
    return (
        all_hash.hexdigest(), macro_hash.hexdigest(),
        macro_position_hash.hexdigest(), macro_positions, component_count,
        {
            'declared_component_count': declared_component_count,
            'component_status_counts': component_status_counts,
            'invalid_orientations': sorted(invalid_orientations),
        })


_WORKER_MACRO_NAMES = None
_WORKER_EXPECTED_COMPONENT_NAMES = None
_WORKER_VALIDATE_ARCHIVE_FRAME = True


def initialize_parse_worker(macro_names, expected_component_names,
                            validate_archive_frame):
    global _WORKER_MACRO_NAMES
    global _WORKER_EXPECTED_COMPONENT_NAMES
    global _WORKER_VALIDATE_ARCHIVE_FRAME
    _WORKER_MACRO_NAMES = macro_names
    _WORKER_EXPECTED_COMPONENT_NAMES = expected_component_names
    _WORKER_VALIDATE_ARCHIVE_FRAME = validate_archive_frame


def parse_coordinate_worker(path):
    return parse_coordinate_signatures(
        path, _WORKER_MACRO_NAMES, _WORKER_EXPECTED_COMPONENT_NAMES,
        validate_archive_frame=_WORKER_VALIDATE_ARCHIVE_FRAME)


def macro_legality(positions, macro_sizes, core_bbox,
                   overlap_tolerance_dbu=0):
    """Check orientation-aware macro bounds and material non-overlap.

    The CP-SAT legalizer works on normalized integer coordinates and the DEF
    writer snaps to a 10-DBU grid.  Preserve and report edge slivers up to
    0.1 micron as quantization contacts, while rejecting larger overlaps.
    """
    x0, y0, x1, y1 = core_bbox
    rectangles = {}
    out_of_bounds = []
    for name, (x, y, orientation, _) in positions.items():
        width, height = macro_sizes[name]
        if orientation in ROTATED_ORIENTATIONS:
            width, height = height, width
        rectangle = (x, y, x + width, y + height)
        rectangles[name] = rectangle
        if (rectangle[0] < x0 or rectangle[1] < y0
                or rectangle[2] > x1 or rectangle[3] > y1):
            out_of_bounds.append(name)

    overlaps = []
    tolerated_overlaps = []
    names = sorted(rectangles)
    for index, left_name in enumerate(names):
        ax0, ay0, ax1, ay1 = rectangles[left_name]
        for right_name in names[index + 1:]:
            bx0, by0, bx1, by1 = rectangles[right_name]
            overlap_x = min(ax1, bx1) - max(ax0, bx0)
            overlap_y = min(ay1, by1) - max(ay0, by0)
            if overlap_x > 0 and overlap_y > 0:
                item = {
                    'macros': [left_name, right_name],
                    'overlap_x_dbu': overlap_x,
                    'overlap_y_dbu': overlap_y,
                }
                if (overlap_x <= overlap_tolerance_dbu
                        or overlap_y <= overlap_tolerance_dbu):
                    tolerated_overlaps.append(item)
                else:
                    overlaps.append(item)
    return {
        'out_of_bounds_macros': out_of_bounds,
        'overlapping_macro_pairs': overlaps,
        'tolerated_quantization_overlap_pairs': tolerated_overlaps,
        'overlap_tolerance_dbu': overlap_tolerance_dbu,
        'passed': not out_of_bounds and not overlaps,
    }


def validated_archive_manifest(root):
    """Verify that the archive tool previously tested this exact file set."""
    path = os.path.join(root, 'candidate_archive_manifest.json')
    with open(path, encoding='utf-8') as stream:
        manifest = json.load(stream)
    records = manifest.get('records', [])
    by_name = {
        row.get('archive_file'): row for row in records
        if isinstance(row, dict)
    }
    names = sorted(
        name for name in os.listdir(root)
        if re.fullmatch(r'cfg_\d+_final\.def\.zst', name))
    return (
        manifest.get('passed') is True
        and manifest.get('archive_count') == 1000
        and manifest.get('expected_count') == 1000
        and manifest.get('remaining_raw_count') == 0
        and len(records) == 1000
        and set(by_name) == set(names)
        and all(
            os.path.getsize(os.path.join(root, name))
            == by_name[name].get('compressed_bytes')
            and isinstance(by_name[name].get('compressed_sha256'), str)
            and len(by_name[name]['compressed_sha256']) == 64
            for name in names))


def displacement(reference, positions, core_diagonal):
    distances = []
    moved = 0
    for name, (x0, y0, _, _) in reference.items():
        x1, y1, _, _ = positions[name]
        distance = math.hypot(x1 - x0, y1 - y0)
        distances.append(distance)
        moved += distance > 0
    mean_distance = sum(distances) / len(distances) if distances else 0.0
    return {
        'moved_macros_vs_first': moved,
        'moved_macro_fraction_vs_first': moved / len(distances) if distances else 0.0,
        'mean_macro_displacement_dbu_vs_first': mean_distance,
        'mean_macro_displacement_core_fraction_vs_first': (
            mean_distance / core_diagonal if core_diagonal else 0.0),
        'max_macro_displacement_dbu_vs_first': max(distances, default=0.0),
    }


def summarize_sampling(configs):
    continuous_bounds = {
        'target_density': (0.70, 0.90),
        'density_weight': (1e-5, 1e-3),
        'learning_rate': (1e-3, 0.032),
        'gamma': (2.0, 10.0),
        'gp_noise_ratio': (0.01, 0.05),
        'random_seed': (1, 100000),
        'macro_halo_x': (0, 10),
        'macro_halo_y': (0, 10),
    }
    expected_categories = {
        'stop_overflow': {0.05, 0.07, 0.10, 0.15},
        'wirelength': {'weighted_average', 'logsumexp'},
        'iteration': {800, 1000, 1200, 1500},
    }
    summary = {}
    checks = {'configuration_count_is_1000': len(configs) == 1000}
    for key, (lower, upper) in continuous_bounds.items():
        values = [item[key] for item in configs]
        summary[key] = {
            'min': min(values), 'max': max(values),
            'unique_count': len(set(values)),
        }
        checks[f'{key}_within_manuscript_range'] = all(
            lower <= value <= upper for value in values)
    for key, expected in expected_categories.items():
        values = [item[key] for item in configs]
        counts = {str(value): values.count(value) for value in sorted(set(values))}
        summary[key] = {'counts': counts}
        checks[f'{key}_uses_exact_manuscript_choices'] = set(values) == expected
    checks['macro_halo_is_symmetric'] = all(
        item['macro_halo_x'] == item['macro_halo_y'] for item in configs)
    parameter_vectors = {
        json.dumps({key: value for key, value in item.items()
                    if key != 'config_id'}, sort_keys=True)
        for item in configs
    }
    checks['all_1000_parameter_vectors_unique'] = len(parameter_vectors) == 1000
    return summary, checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--circuit_dir', required=True)
    parser.add_argument('--benchmark_dir', required=True)
    parser.add_argument('--max_files', type=int, default=50,
                        help='Check the first N final DEFs; 0 checks all')
    parser.add_argument('--min_full_unique_fraction', type=float, default=0.95)
    parser.add_argument('--min_macro_unique_fraction', type=float, default=0.95)
    parser.add_argument(
        '--min_material_macro_fraction', type=float, default=0.90,
        help='Required fraction of non-reference DEFs that move at least half '
             'the macros by at least 1%% of the core diagonal on average')
    parser.add_argument(
        '--min_individual_macro_unique_fraction', type=float, default=0.25,
        help='Minimum coordinate-identity fraction required for every '
             'individual macro across the checked corpus')
    parser.add_argument(
        '--min_individual_macro_span_fraction', type=float, default=0.05,
        help='Minimum x/y range diagonal, relative to the core diagonal, '
             'required for every individual macro')
    parser.add_argument('--output', default=None)
    parser.add_argument(
        '--trust_validated_archives', action='store_true',
        help='For .zst inputs, trust the exact 1,000-file manifest previously '
             'produced after zstd -t validation and stop decompression at '
             'END COMPONENTS instead of draining routing/net sections')
    parser.add_argument(
        '--parse_jobs', type=int, default=4,
        help='Number of DEF coordinate parsers to run concurrently')
    args = parser.parse_args()
    if args.parse_jobs < 1:
        parser.error('--parse_jobs must be at least 1')

    root = os.path.abspath(os.path.expanduser(args.circuit_dir))
    benchmark = os.path.abspath(os.path.expanduser(args.benchmark_dir))
    output = args.output or os.path.join(root, 'diversity_report.json')
    files_by_config = {}
    for name in os.listdir(root):
        if re.fullmatch(r'cfg_\d+_final\.def', name):
            files_by_config[name[:-len('.def')]] = name
        elif re.fullmatch(r'cfg_\d+_final\.def\.zst', name):
            key = name[:-len('.def.zst')]
            files_by_config.setdefault(key, name)
    files = sorted(files_by_config.values(), key=config_index)
    if args.max_files > 0:
        files = files[:args.max_files]
    if len(files) < 2:
        raise SystemExit('At least two final DEFs are required for diversity verification')
    archive_source_integrity = True
    if args.trust_validated_archives:
        archive_source_integrity = validated_archive_manifest(root)
        if not archive_source_integrity:
            raise SystemExit(
                '--trust_validated_archives requires an exact passing '
                'candidate_archive_manifest.json')

    circuit_data = load_chipbench_circuit(benchmark, use_reference=False)
    macro_names = set(circuit_data['_macro_names'])
    macro_sizes = {
        name: tuple(circuit_data['_sizes_def'][index])
        for index, name in enumerate(circuit_data['_macro_names'])
    }
    x0, y0, x1, y1 = circuit_data['_norm_bbox']
    core_diagonal = math.hypot(x1 - x0, y1 - y0)
    _, expected_component_names = parse_component_names(
        circuit_data['_pre_place_def'])
    with open(os.path.join(root, 'configs.json'), encoding='utf-8') as stream:
        configs = json.load(stream)
    config_map = {item['config_id']: item for item in configs}
    sampling_summary, sampling_checks = summarize_sampling(configs)
    exact_config_ids = [
        f'cfg_{index:03d}' for index in range(len(configs))]
    configs_have_exact_ids = (
        [item.get('config_id') for item in configs] == exact_config_ids
        and len(config_map) == len(configs))
    try:
        with open(os.path.join(root, 'generation_status.json'),
                  encoding='utf-8') as stream:
            generation_status = json.load(stream)
    except (OSError, ValueError):
        generation_status = {}

    rows = []
    first_positions = None
    position_history = {name: [] for name in macro_names}
    orientation_history = {name: set() for name in macro_names}
    status_history = {name: set() for name in macro_names}
    expected_component_count = len(expected_component_names)
    overlap_tolerance_dbu = max(
        10, int(math.ceil(0.1 * circuit_data['_def_units'])))
    all_legality_passed = True
    paths = [os.path.join(root, name) for name in files]
    validate_archive_frame = not args.trust_validated_archives
    if args.parse_jobs == 1:
        parsed_files = [
            parse_coordinate_signatures(
                path, macro_names, expected_component_names,
                validate_archive_frame=(
                    validate_archive_frame
                    or not path.endswith('.zst')))
            for path in paths
        ]
    else:
        # The Linux server uses fork, so the large expected-component set is
        # copy-on-write shared. executor.map preserves deterministic file
        # order while parallelizing independent DEF/zstd streams.
        with ProcessPoolExecutor(
                max_workers=args.parse_jobs,
                initializer=initialize_parse_worker,
                initargs=(
                    macro_names, expected_component_names,
                    validate_archive_frame)) as executor:
            parsed_files = list(executor.map(
                parse_coordinate_worker, paths, chunksize=1))
    for name, parsed in zip(files, parsed_files):
        path = os.path.join(root, name)
        (all_signature, macro_signature, macro_position_signature,
         positions, component_count, structure) = parsed
        logical_name = name[:-len('.zst')] if name.endswith('.zst') else name
        config_id = logical_name[:-len('_final.def')]
        legality = macro_legality(
            positions, macro_sizes, circuit_data['_norm_bbox'],
            overlap_tolerance_dbu)
        all_legality_passed = all_legality_passed and legality['passed']
        for macro_name, (x_value, y_value, orientation, status) in (
                positions.items()):
            position_history[macro_name].append((x_value, y_value))
            orientation_history[macro_name].add(orientation)
            status_history[macro_name].add(status)
        row = {
            'config_id': config_id,
            'def_file': logical_name,
            'source_file': name,
            'component_count': component_count,
            'macro_count': len(positions),
            'all_coordinate_sha256': all_signature,
            'macro_coordinate_sha256': macro_signature,
            'macro_position_xy_sha256': macro_position_signature,
            'macro_positions_xy': {
                macro_name: [value[0], value[1]]
                for macro_name, value in sorted(positions.items())
            },
            'hyperparameters': config_map.get(config_id),
            'declared_component_count':
                structure['declared_component_count'],
            'component_status_counts':
                structure['component_status_counts'],
            'invalid_orientations': structure['invalid_orientations'],
            'macro_status_counts': {
                status: sum(
                    value[3] == status for value in positions.values())
                for status in ('PLACED', 'FIXED')
            },
            'macro_legality': legality,
        }
        if first_positions is None:
            first_positions = positions
            row.update({
                'moved_macros_vs_first': 0,
                'moved_macro_fraction_vs_first': 0.0,
                'mean_macro_displacement_dbu_vs_first': 0.0,
                'mean_macro_displacement_core_fraction_vs_first': 0.0,
                'max_macro_displacement_dbu_vs_first': 0.0,
            })
        else:
            row.update(displacement(first_positions, positions, core_diagonal))
        rows.append(row)

    n = len(rows)
    unique_full = len({row['all_coordinate_sha256'] for row in rows})
    unique_macro = len({row['macro_coordinate_sha256'] for row in rows})
    unique_macro_positions = len({
        row['macro_position_xy_sha256'] for row in rows})
    unique_hyperparameters = len({
        json.dumps({key: value for key, value in row['hyperparameters'].items()
                    if key != 'config_id'}, sort_keys=True)
        for row in rows
    })
    materially_distinct = sum(
        row['moved_macro_fraction_vs_first'] >= 0.5
        and row['mean_macro_displacement_core_fraction_vs_first'] >= 0.01
        for row in rows[1:])
    material_fraction = materially_distinct / (n - 1)
    individual_macro_mobility = {}
    for name in sorted(macro_names):
        values = position_history[name]
        xs = [value[0] for value in values]
        ys = [value[1] for value in values]
        unique_count = len(set(values))
        moved_count = sum(value != values[0] for value in values[1:])
        span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        individual_macro_mobility[name] = {
            'unique_position_count': unique_count,
            'unique_position_fraction': unique_count / n,
            'moved_samples_vs_first': moved_count,
            'moved_sample_fraction_vs_first': (
                moved_count / (n - 1) if n > 1 else 0.0),
            'x_span_dbu': max(xs) - min(xs),
            'y_span_dbu': max(ys) - min(ys),
            'span_core_diagonal_fraction': (
                span / core_diagonal if core_diagonal else 0.0),
            'orientations': sorted(orientation_history[name]),
            'def_statuses': sorted(status_history[name]),
        }
    minimum_individual_unique_fraction = min(
        row['unique_position_fraction']
        for row in individual_macro_mobility.values())
    minimum_individual_span_fraction = min(
        row['span_core_diagonal_fraction']
        for row in individual_macro_mobility.values())
    all_individual_macros_mobile = all(
        row['unique_position_count'] > 1
        for row in individual_macro_mobility.values())
    all_macros_fixed_for_handoff = all(
        row['def_statuses'] == ['FIXED']
        for row in individual_macro_mobility.values())
    checked_config_ids = [row['config_id'] for row in rows]
    content_checks = {
        'configs_have_exact_contiguous_ids': configs_have_exact_ids,
        'archive_source_integrity': archive_source_integrity,
        'checked_files_have_known_unique_config_ids': (
            len(set(checked_config_ids)) == n
            and all(config_id in config_map
                    for config_id in checked_config_ids)),
        'generation_status_success_for_checked_files': all(
            generation_status.get(config_id, {}).get('status') == 'success'
            for config_id in checked_config_ids),
        'component_identity_matches_input_def': all(
            row['component_count'] == expected_component_count
            and row['declared_component_count'] == expected_component_count
            for row in rows),
        'valid_component_orientations': all(
            not row['invalid_orientations'] for row in rows),
        'all_macros_legal_within_core_and_nonoverlapping':
            all_legality_passed,
        'all_macros_fixed_only_for_downstream_handoff':
            all_macros_fixed_for_handoff,
        'all_individual_macros_move_across_corpus':
            all_individual_macros_mobile,
        'individual_macro_unique_fraction_threshold': (
            minimum_individual_unique_fraction
            >= args.min_individual_macro_unique_fraction),
        'individual_macro_span_threshold': (
            minimum_individual_span_fraction
            >= args.min_individual_macro_span_fraction),
    }
    report = {
        'circuit_dir': root,
        'benchmark_dir': benchmark,
        'checked_files': n,
        'unique_hyperparameter_sets': unique_hyperparameters,
        'unique_all_component_placements': unique_full,
        'unique_macro_placements': unique_macro,
        'unique_macro_position_placements': unique_macro_positions,
        'full_unique_fraction': unique_full / n,
        'macro_unique_fraction': unique_macro / n,
        'macro_position_unique_fraction': unique_macro_positions / n,
        'materially_distinct_macro_placements_vs_first': materially_distinct,
        'material_macro_fraction_vs_first': material_fraction,
        'expected_component_count': expected_component_count,
        'core_diagonal_dbu': core_diagonal,
        'material_overlap_tolerance_dbu': overlap_tolerance_dbu,
        'material_overlap_tolerance_microns': (
            overlap_tolerance_dbu / circuit_data['_def_units']),
        'trusted_prevalidated_archives':
            bool(args.trust_validated_archives),
        'minimum_individual_macro_unique_fraction':
            minimum_individual_unique_fraction,
        'minimum_individual_macro_span_core_diagonal_fraction':
            minimum_individual_span_fraction,
        'fixed_coordinate_macro_count': sum(
            row['unique_position_count'] == 1
            for row in individual_macro_mobility.values()),
        'individual_macro_mobility': individual_macro_mobility,
        'content_integrity_checks': content_checks,
        'thresholds': {
            'min_full_unique_fraction': args.min_full_unique_fraction,
            'min_macro_unique_fraction': args.min_macro_unique_fraction,
            'min_material_macro_fraction': args.min_material_macro_fraction,
            'min_individual_macro_unique_fraction':
                args.min_individual_macro_unique_fraction,
            'min_individual_macro_span_fraction':
                args.min_individual_macro_span_fraction,
            'material_definition': (
                'at least 50% of macros moved and mean displacement is at '
                'least 1% of the core diagonal versus the first placement'),
        },
        'sampling_summary': sampling_summary,
        'sampling_checks': sampling_checks,
        'samples': rows,
    }
    report['passed'] = (
        all(sampling_checks.values())
        and
        unique_hyperparameters == n
        and report['full_unique_fraction'] >= args.min_full_unique_fraction
        and report['macro_unique_fraction'] >= args.min_macro_unique_fraction
        and report['macro_position_unique_fraction']
            >= args.min_macro_unique_fraction
        and material_fraction >= args.min_material_macro_fraction
        and all(content_checks.values()))
    temporary = output + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    os.replace(temporary, output)
    print(json.dumps({key: report[key] for key in [
        'checked_files', 'unique_hyperparameter_sets',
        'unique_all_component_placements', 'unique_macro_placements',
        'unique_macro_position_placements',
        'full_unique_fraction', 'macro_unique_fraction',
        'macro_position_unique_fraction',
        'material_macro_fraction_vs_first',
        'minimum_individual_macro_unique_fraction',
        'minimum_individual_macro_span_core_diagonal_fraction',
        'fixed_coordinate_macro_count', 'content_integrity_checks', 'passed',
    ]}, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
