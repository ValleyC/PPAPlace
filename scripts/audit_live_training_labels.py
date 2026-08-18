#!/usr/bin/env python3
"""Audit every currently available training DEF/post-GRT label pair."""

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ppaplace.data import load_chipbench_circuit
from scripts.analyze_label_fidelity import (
    POSITION_IDENTITY_TOLERANCE,
    tolerant_position_group_count,
)
from scripts.audit_reproduction import (
    def_all_and_fidelity_placement_metrics,
    source_training_labels,
)


def config_index(name):
    match = re.search(r'cfg_(\d+)', name)
    return int(match.group(1)) if match else 10**9


def label_names(grt_dir):
    if not os.path.isdir(grt_dir):
        return []
    return sorted(
        (name for name in os.listdir(grt_dir)
         if re.fullmatch(r'cfg_\d+_final_grt\.json', name)),
        key=config_index)


def label_name_sha256(names):
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()


def stable_file_sha256(path):
    """Hash one regular file and reject replacement/mutation while reading."""
    before = os.stat(path)
    digest = hashlib.sha256()
    byte_count = 0
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
            byte_count += len(chunk)
    after = os.stat(path)
    before_fingerprint = (
        before.st_dev, before.st_ino, before.st_size,
        before.st_mtime_ns, before.st_ctime_ns,
    )
    after_fingerprint = (
        after.st_dev, after.st_ino, after.st_size,
        after.st_mtime_ns, after.st_ctime_ns,
    )
    if before_fingerprint != after_fingerprint or byte_count != before.st_size:
        raise RuntimeError(f'file changed while hashing: {path}')
    return digest.hexdigest()


def label_content_sha256(grt_dir, names):
    """Hash the exact captured label inventory, independent of later files."""
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode('utf-8'))
        digest.update(b'\0')
        digest.update(stable_file_sha256(
            os.path.join(grt_dir, name)).encode('ascii'))
        digest.update(b'\n')
    return digest.hexdigest()


def tolerance_aware_duplicate_placements(
        config_ids, placements, tolerance=POSITION_IDENTITY_TOLERANCE):
    """Return placement pairs whose every macro position is near-identical."""
    duplicates = []
    for left in range(len(placements)):
        for right in range(left + 1, len(placements)):
            if all(
                math.dist(left_position, right_position) <= tolerance
                for left_position, right_position in zip(
                    placements[left], placements[right])
            ):
                duplicates.append([config_ids[left], config_ids[right]])
    return duplicates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--circuit_dir', required=True)
    parser.add_argument('--benchmark_dir', required=True)
    parser.add_argument(
        '--expected_count', type=int,
        help='Require this exact input-label count at audit start.')
    parser.add_argument(
        '--expected_signature',
        help='Require this SHA256 of the sorted input-label filenames.')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    root = os.path.abspath(os.path.expanduser(args.circuit_dir))
    benchmark = os.path.abspath(os.path.expanduser(args.benchmark_dir))
    output = args.output or os.path.join(
        root, 'live_label_content_audit.json')
    grt_dir = os.path.join(root, 'grt_jsons')
    names = label_names(grt_dir)
    start_snapshot = {
        'count': len(names),
        'filename_sha256': label_name_sha256(names),
    }
    start_label_content_sha256 = label_content_sha256(grt_dir, names)
    with open(os.path.join(root, 'configs.json'), encoding='utf-8') as stream:
        configs = json.load(stream)
    config_by_id = {row['config_id']: row for row in configs}
    with open(os.path.join(root, 'generation_status.json'),
              encoding='utf-8') as stream:
        generation_status = json.load(stream)
    with open(os.path.join(root, 'diversity_report.json'),
              encoding='utf-8') as stream:
        diversity = json.load(stream)
    diversity_by_id = {
        row['config_id']: row for row in diversity.get('samples', [])
    }
    circuit_data = load_chipbench_circuit(benchmark, use_reference=False)
    position_history = {
        name: [] for name in circuit_data['_macro_names']
    }
    normalized_position_history = {
        name: [] for name in circuit_data['_macro_names']
    }
    placement_position_history = []

    rows = []
    errors = []
    for name in names:
        config_id = name[:-len('_final_grt.json')]
        label_path = os.path.join(grt_dir, name)
        def_path = os.path.join(root, f'{config_id}_final.def')
        if not os.path.isfile(def_path):
            # Archived circuits are decompressed into the active queue and
            # restored beside configs.json only after the whole xargs batch
            # returns. Audit successful labels immediately against that exact
            # queued DEF instead of waiting hours or days for batch cleanup.
            queued_def_path = os.path.join(
                root, 'label_queue', f'{config_id}_final.def')
            if os.path.isfile(queued_def_path):
                def_path = queued_def_path
        try:
            if config_id not in config_by_id:
                raise KeyError(f'{config_id} missing from configs.json')
            if generation_status.get(config_id, {}).get('status') != 'success':
                raise ValueError(f'{config_id} generation status is not success')
            if not os.path.isfile(def_path) or os.path.getsize(def_path) == 0:
                raise FileNotFoundError(def_path)
            labels = source_training_labels(label_path)
            ((full_hash, component_count), macro_metrics) = (
                def_all_and_fidelity_placement_metrics(
                    def_path, circuit_data))
            diversity_row = diversity_by_id[config_id]
            if (
                full_hash != diversity_row.get('all_coordinate_sha256')
                or macro_metrics['macro_placement_sha256']
                    != diversity_row.get('macro_coordinate_sha256')
                or macro_metrics['macro_position_xy_sha256']
                    != diversity_row.get('macro_position_xy_sha256')
                or component_count != diversity_row.get('component_count')
            ):
                raise ValueError(
                    f'{config_id} DEF identity does not match diversity report')
            for macro_name, record in macro_metrics['macro_records'].items():
                position_history[macro_name].append((record[0], record[1]))
            for macro_name, position in zip(
                    circuit_data['_macro_names'],
                    macro_metrics['macro_positions_normalized']):
                normalized_position_history[macro_name].append(
                    tuple(position))
            placement_position_history.append(
                [tuple(position) for position in
                 macro_metrics['macro_positions_normalized']])
            rows.append({
                'config_id': config_id,
                'component_count': component_count,
                'macro_count': len(macro_metrics['macro_records']),
                'all_coordinate_sha256': full_hash,
                'macro_coordinate_sha256':
                    macro_metrics['macro_placement_sha256'],
                'macro_position_xy_sha256':
                    macro_metrics['macro_position_xy_sha256'],
                **labels,
            })
        except Exception as exc:
            errors.append({
                'config_id': config_id,
                'error': f'{type(exc).__name__}: {exc}',
            })

    x0, y0, x1, y1 = circuit_data['_norm_bbox']
    core_diagonal = math.hypot(x1 - x0, y1 - y0)
    macro_mobility = {}
    for macro_name, positions in sorted(position_history.items()):
        normalized_positions = normalized_position_history[macro_name]
        if not positions:
            macro_mobility[macro_name] = {
                'unique_position_count': 0,
                'unique_position_fraction': 0.0,
                'tolerant_unique_position_count': 0,
                'tolerant_unique_position_fraction': 0.0,
                'span_core_diagonal_fraction': 0.0,
            }
            continue
        xs = [position[0] for position in positions]
        ys = [position[1] for position in positions]
        tolerant_unique_count = tolerant_position_group_count(
            normalized_positions)
        macro_mobility[macro_name] = {
            'unique_position_count': len(set(positions)),
            'unique_position_fraction': len(set(positions)) / len(positions),
            'tolerant_unique_position_count': tolerant_unique_count,
            'tolerant_unique_position_fraction': (
                tolerant_unique_count / len(normalized_positions)),
            'span_core_diagonal_fraction': (
                math.hypot(max(xs) - min(xs), max(ys) - min(ys))
                / core_diagonal if core_diagonal else 0.0),
        }

    tolerance_aware_duplicate_pairs = tolerance_aware_duplicate_placements(
        [row['config_id'] for row in rows],
        placement_position_history)
    label_unique_counts = {
        key: len({row[key] for row in rows})
        for key in ('WNS', 'TNS', 'Power', 'Area')
    }
    live_end_names = label_names(grt_dir)
    live_end_name_set = set(live_end_names)
    end_names = [name for name in names if name in live_end_name_set]
    end_snapshot = {
        'count': len(end_names),
        'filename_sha256': label_name_sha256(end_names),
    }
    live_end_snapshot = {
        'count': len(live_end_names),
        'filename_sha256': label_name_sha256(live_end_names),
    }
    try:
        end_label_content_sha256 = (
            label_content_sha256(grt_dir, names)
            if end_names == names else None)
    except (OSError, RuntimeError):
        end_label_content_sha256 = None
    audited_snapshot_stable = (
        end_snapshot == start_snapshot
        and end_label_content_sha256 == start_label_content_sha256
    )
    checks = {
        'expected_count_matches_start': (
            args.expected_count is None
            or start_snapshot['count'] == args.expected_count),
        'expected_signature_matches_start': (
            args.expected_signature is None
            or start_snapshot['filename_sha256']
            == args.expected_signature),
        # The audited filename/content set must remain byte-identical. New
        # atomically published labels are allowed because the live corpus is
        # append-only and are reported separately in live_end_snapshot.
        'snapshot_stable': audited_snapshot_stable,
        'audited_label_files_unchanged': audited_snapshot_stable,
        'at_least_two_valid_pairs': len(rows) >= 2,
        'no_invalid_pairs': not errors and len(rows) == len(names),
        'unique_config_ids': (
            len({row['config_id'] for row in rows}) == len(rows)),
        'unique_full_component_placements': (
            len({row['all_coordinate_sha256'] for row in rows})
            == len(rows)),
        'unique_oriented_macro_placements': (
            len({row['macro_coordinate_sha256'] for row in rows})
            == len(rows)),
        'unique_model_input_macro_positions': (
            len({row['macro_position_xy_sha256'] for row in rows})
            == len(rows)),
        'no_tolerance_aware_near_duplicate_model_inputs':
            not tolerance_aware_duplicate_pairs,
        'every_individual_macro_moves': all(
            row['unique_position_count'] > 1
            for row in macro_mobility.values()),
        'every_individual_macro_moves_tolerance_aware': all(
            row['tolerant_unique_position_count'] > 1
            for row in macro_mobility.values()),
        'individual_macro_diversity_thresholds': all(
            row['unique_position_fraction'] >= 0.25
            and row['span_core_diagonal_fraction'] >= 0.05
            for row in macro_mobility.values()),
        'individual_macro_tolerant_diversity_thresholds': all(
            row['tolerant_unique_position_fraction'] >= 0.25
            and row['span_core_diagonal_fraction'] >= 0.05
            for row in macro_mobility.values()),
        'core_area_fixed': label_unique_counts['Area'] == 1,
        'ppa_vectors_not_collapsed': len({
            (row['WNS'], row['TNS'], row['Power']) for row in rows
        }) > 1,
        'individual_ppa_fields_not_collapsed': all(
            label_unique_counts[key] > 1
            for key in ('WNS', 'TNS', 'Power')),
    }
    report = {
        'generated_at_utc': datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        'circuit_dir': root,
        'benchmark_dir': benchmark,
        'start_snapshot': start_snapshot,
        'end_snapshot': end_snapshot,
        'live_end_snapshot': live_end_snapshot,
        'live_append_only_growth_count': (
            len(live_end_names) - len(names)
            if set(names).issubset(live_end_name_set) else None),
        'start_label_content_sha256': start_label_content_sha256,
        'end_label_content_sha256': end_label_content_sha256,
        'label_pair_count': len(rows),
        'label_unique_counts': label_unique_counts,
        'position_identity_tolerance': POSITION_IDENTITY_TOLERANCE,
        'tolerance_aware_near_duplicate_model_input_pairs':
            tolerance_aware_duplicate_pairs,
        'individual_macro_mobility': macro_mobility,
        'checks': checks,
        'errors': errors,
        'pairs': rows,
        'passed': all(checks.values()),
    }
    temporary = f'{output}.tmp.{os.getpid()}'
    with open(temporary, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    published_output = (
        output if report['passed'] else f'{output}.last_failed.json')
    os.replace(temporary, published_output)
    print(json.dumps({
        'report_path': published_output,
        'label_pair_count': report['label_pair_count'],
        'label_unique_counts': label_unique_counts,
        'minimum_individual_macro_unique_fraction': min(
            row['unique_position_fraction']
            for row in macro_mobility.values()) if macro_mobility else 0.0,
        'minimum_individual_macro_tolerant_unique_fraction': min(
            row['tolerant_unique_position_fraction']
            for row in macro_mobility.values()) if macro_mobility else 0.0,
        'minimum_individual_macro_span_core_diagonal_fraction': min(
            row['span_core_diagonal_fraction']
            for row in macro_mobility.values()) if macro_mobility else 0.0,
        'checks': checks,
        'passed': report['passed'],
    }, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
