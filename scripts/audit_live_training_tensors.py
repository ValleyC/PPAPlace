#!/usr/bin/env python3
"""Audit every stable live label pair through the production tensor loader."""

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from ppaplace.data import load_chipbench_circuit, parse_placement_state
from ppaplace.features import (
    MIXED_SIZE_SPATIAL_CHANNELS,
    MIXED_SIZE_SPATIAL_REPRESENTATION,
    compute_mixed_size_spatial_grid,
    compute_node_features,
)
from ppaplace.model import PPAPredictor
from scripts.audit_reproduction import (
    source_training_labels,
)
from scripts.audit_live_training_labels import label_content_sha256


LABEL_KEYS = ('WNS', 'TNS', 'Power', 'Area')


def config_index(name):
    match = re.search(r'cfg_(\d+)', name)
    return int(match.group(1)) if match else 10**9


def label_names(circuit_dir):
    grt_dir = os.path.join(circuit_dir, 'grt_jsons')
    if not os.path.isdir(grt_dir):
        return []
    return sorted(
        (name for name in os.listdir(grt_dir)
         if re.fullmatch(r'cfg_\d+_final_grt\.json', name)),
        key=config_index)


def label_name_sha256(names):
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()


def label_file_fingerprints(circuit_dir, names):
    grt_dir = os.path.join(circuit_dir, 'grt_jsons')
    fingerprints = {}
    for name in names:
        row = os.stat(os.path.join(grt_dir, name))
        fingerprints[name] = (
            row.st_dev, row.st_ino, row.st_size,
            row.st_mtime_ns, row.st_ctime_ns,
        )
    return fingerprints


def label_files_match_fingerprints(circuit_dir, fingerprints):
    try:
        return label_file_fingerprints(
            circuit_dir, fingerprints) == fingerprints
    except OSError:
        return False


def content_audit_names(path, circuit, expected_count, expected_signature):
    """Load the exact passed content-audit inventory used for tensor replay."""
    with open(path, encoding='utf-8') as stream:
        report = json.load(stream)
    checks = report.get('checks', {})
    pairs = report.get('pairs', [])
    config_ids = [row.get('config_id') for row in pairs]
    names = sorted(
        (f'{config_id}_final_grt.json' for config_id in config_ids),
        key=config_index)
    expected_snapshot = {
        'count': expected_count,
        'filename_sha256': expected_signature,
    }
    if (
        report.get('passed') is not True
        or not isinstance(checks, dict)
        or not checks
        or not all(value is True for value in checks.values())
        or report.get('label_pair_count') != expected_count
        or report.get('start_snapshot') != expected_snapshot
        or report.get('end_snapshot') != expected_snapshot
        or len(config_ids) != expected_count
        or len(set(config_ids)) != expected_count
        or any(
            not isinstance(config_id, str)
            or re.fullmatch(r'cfg_\d+', config_id) is None
            for config_id in config_ids)
        or label_name_sha256(names) != expected_signature
        or not re.fullmatch(
            r'[0-9a-f]{64}',
            str(report.get('start_label_content_sha256')))
        or report.get('end_label_content_sha256')
            != report.get('start_label_content_sha256')
    ):
        raise ValueError(
            f'{circuit}: content audit is not an exact passing snapshot: '
            f'{path}')
    return names, report['start_label_content_sha256']


def resolve_def(circuit_dir, config_id):
    candidates = [
        os.path.join(circuit_dir, f'{config_id}_final.def'),
        os.path.join(
            circuit_dir, 'label_queue', f'{config_id}_final.def'),
    ]
    for path in candidates:
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            return path
    raise FileNotFoundError(candidates[0])


def tensor_sha256(node_features, spatial_grid):
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(node_features).tobytes())
    digest.update(np.ascontiguousarray(spatial_grid).tobytes())
    return digest.hexdigest()


def array_sha256(array):
    return hashlib.sha256(
        np.ascontiguousarray(array).tobytes()).hexdigest()


def audit_circuit(
        circuit_dir, benchmark_dir, names, snapshot_guard=None):
    circuit_data = load_chipbench_circuit(
        benchmark_dir, use_reference=False)
    macro_count = len(circuit_data['_macro_names'])
    component_count = len(circuit_data['_component_names'])
    standard_cell_count = int(
        (~circuit_data['_component_is_macro']).sum())
    full_net_count = int(circuit_data['_full_net_count'])
    full_net_pin_count = len(circuit_data['_full_net_ids'])
    node_features_all = []
    spatial_grids = []
    labels_all = []
    tensor_hashes = []
    channel_hashes = [
        [] for _ in MIXED_SIZE_SPATIAL_CHANNELS]
    macro_def_fixed_record_counts = []
    macro_position_history = [
        [] for _ in circuit_data['_macro_names']]
    rows = []
    errors = []
    snapshot_change_detected_early = False

    for name in names:
        # Live label directories are append-only. Once the filename set no
        # longer matches the caller snapshot, the final stability gate is
        # guaranteed to fail; stop rebuilding expensive production tensors
        # and publish the attempt as an unstable diagnostic instead.
        if snapshot_guard is not None and not snapshot_guard():
            snapshot_change_detected_early = True
            errors.append({
                'config_id': None,
                'error': 'snapshot filename set changed during tensor audit',
            })
            break
        config_id = name[:-len('_final_grt.json')]
        label_path = os.path.join(circuit_dir, 'grt_jsons', name)
        try:
            def_path = resolve_def(circuit_dir, config_id)
            labels = source_training_labels(label_path)
            placement = parse_placement_state(def_path, circuit_data)
            positions = placement['macro_positions']
            node_features = np.asarray(
                compute_node_features(
                    positions, placement['macro_sizes'],
                    placement['macro_nets']),
                dtype=np.float32)
            spatial_grid = np.asarray(
                compute_mixed_size_spatial_grid(placement),
                dtype=np.float32)
            label_vector = np.asarray(
                [labels[key] for key in LABEL_KEYS], dtype=np.float32)
            if (
                placement['component_positions'].shape
                    != (component_count, 2)
                or placement['component_sizes'].shape
                    != (component_count, 2)
                or len(placement['pin_positions'])
                    != full_net_pin_count
                or len(placement['pin_net_ids'])
                    != full_net_pin_count
                or placement['net_count'] != full_net_count
                or len(placement['component_statuses'])
                    != component_count
            ):
                raise ValueError(
                    'Incomplete mixed-size placement inventory')
            node_features_all.append(node_features)
            spatial_grids.append(spatial_grid)
            labels_all.append(label_vector)
            tensor_hash = tensor_sha256(node_features, spatial_grid)
            tensor_hashes.append(tensor_hash)
            sample_channel_hashes = [
                array_sha256(spatial_grid[channel])
                for channel in range(len(MIXED_SIZE_SPATIAL_CHANNELS))]
            for hashes, digest in zip(
                    channel_hashes, sample_channel_hashes):
                hashes.append(digest)
            macro_def_fixed_record_counts.append(
                int(placement['macro_def_fixed_record_count']))
            for index, position in enumerate(
                    placement['macro_positions']):
                macro_position_history[index].append(
                    tuple(float(value) for value in position))
            rows.append({
                'config_id': config_id,
                'node_shape': list(node_features.shape),
                'spatial_shape': list(spatial_grid.shape),
                'label_shape': list(label_vector.shape),
                'tensor_sha256': tensor_hash,
                'spatial_channel_sha256': dict(zip(
                    MIXED_SIZE_SPATIAL_CHANNELS,
                    sample_channel_hashes)),
                'spatial_channel_nonzero': dict(zip(
                    MIXED_SIZE_SPATIAL_CHANNELS,
                    [
                        int(np.count_nonzero(spatial_grid[channel]))
                        for channel in range(
                            len(MIXED_SIZE_SPATIAL_CHANNELS))
                    ])),
                'macro_def_fixed_record_count': int(
                    placement['macro_def_fixed_record_count']),
                **labels,
            })
        except Exception as exc:
            errors.append({
                'config_id': config_id,
                'error': f'{type(exc).__name__}: {exc}',
            })

    nodes = np.stack(node_features_all) if node_features_all else np.empty(
        (0, macro_count, 8), dtype=np.float32)
    spatials = np.stack(spatial_grids) if spatial_grids else np.empty(
        (0, 5, 64, 64), dtype=np.float32)
    labels = np.stack(labels_all) if labels_all else np.empty(
        (0, 4), dtype=np.float32)
    forward_shape = None
    forward_finite = False
    if len(nodes) >= 2:
        try:
            torch.manual_seed(0)
            model = PPAPredictor()
            model.eval()
            with torch.no_grad():
                predictions = model(
                    torch.tensor(nodes[:2], dtype=torch.float32),
                    torch.tensor(
                        circuit_data['edge_index'], dtype=torch.long),
                    torch.tensor(spatials[:2], dtype=torch.float32),
                    torch.tensor(
                        circuit_data['edge_weights'], dtype=torch.float32),
                )
            forward_shape = list(predictions.shape)
            forward_finite = bool(torch.isfinite(predictions).all())
        except Exception as exc:
            errors.append({
                'config_id': None,
                'error': f'model forward: {type(exc).__name__}: {exc}',
            })

    unique_labels = {
        key: len({row[key] for row in rows}) for key in LABEL_KEYS
    }
    channel_unique_counts = dict(zip(
        MIXED_SIZE_SPATIAL_CHANNELS,
        [len(set(hashes)) for hashes in channel_hashes]))
    channel_ranges = {
        channel_name: {
            'minimum': (
                float(spatials[:, channel].min())
                if len(spatials) else None),
            'maximum': (
                float(spatials[:, channel].max())
                if len(spatials) else None),
        }
        for channel, channel_name in enumerate(
            MIXED_SIZE_SPATIAL_CHANNELS)
    }
    macro_position_unique_counts = {
        name: len(set(positions))
        for name, positions in zip(
            circuit_data['_macro_names'], macro_position_history)
    }
    checks = {
        'at_least_two_samples': len(rows) >= 2,
        'no_invalid_samples': not errors and len(rows) == len(names),
        'unique_config_ids': (
            len({row['config_id'] for row in rows}) == len(rows)),
        'tensor_shapes_valid': (
            nodes.shape == (len(rows), macro_count, 8)
            and spatials.shape == (len(rows), 5, 64, 64)
            and labels.shape == (len(rows), 4)),
        'tensors_finite': (
            bool(np.isfinite(nodes).all())
            and bool(np.isfinite(spatials).all())),
        'spatial_tensors_bounded_zero_one': (
            bool((spatials >= 0.0).all())
            and bool((spatials <= 1.0).all())
            if len(spatials) else False),
        'complete_mixed_size_inventory': (
            component_count == macro_count + standard_cell_count
            and macro_count > 0
            and standard_cell_count > 0
            and full_net_count > 0
            and full_net_pin_count >= 2 * full_net_count),
        'every_spatial_channel_nonzero_per_sample': (
            bool(np.all(
                np.count_nonzero(spatials, axis=(2, 3)) > 0))
            if len(spatials) else False),
        'spatial_channels_not_collapsed': (
            len(rows) >= 2
            and all(
                count > 1
                for count in channel_unique_counts.values())),
        'standard_cell_density_candidate_specific': (
            len(channel_hashes[0]) == len(rows)
            and len(set(channel_hashes[0])) == len(rows)),
        'macro_def_constraint_statuses_parsed': (
            len(macro_def_fixed_record_counts) == len(rows)
            and all(
                0 <= count <= macro_count
                for count in macro_def_fixed_record_counts)),
        'all_macros_fixed_in_label_handoff': (
            len(macro_def_fixed_record_counts) == len(rows)
            and all(
                count == macro_count
                for count in macro_def_fixed_record_counts)),
        'every_macro_position_changes_across_samples': (
            len(rows) >= 2
            and all(
                count > 1
                for count in macro_position_unique_counts.values())),
        'labels_finite': bool(np.isfinite(labels).all()),
        'power_nonnegative': (
            bool((labels[:, 2] >= 0).all()) if len(labels) else False),
        'area_positive': (
            bool((labels[:, 3] > 0).all()) if len(labels) else False),
        'area_fixed': unique_labels['Area'] == 1,
        'ppa_vectors_not_collapsed': len({
            (row['WNS'], row['TNS'], row['Power']) for row in rows
        }) > 1,
        'individual_ppa_fields_not_collapsed': all(
            unique_labels[key] > 1
            for key in ('WNS', 'TNS', 'Power')),
        'model_input_tensors_unique': (
            len(tensor_hashes) == len(set(tensor_hashes)) == len(rows)),
        'forward_shape_valid': forward_shape == [2, 4],
        'forward_finite': forward_finite,
    }
    return {
        'sample_count': len(rows),
        'node_shape': list(nodes.shape),
        'spatial_shape': list(spatials.shape),
        'label_shape': list(labels.shape),
        'edge_index_shape': list(
            np.asarray(circuit_data['edge_index']).shape),
        'spatial_representation':
            MIXED_SIZE_SPATIAL_REPRESENTATION,
        'spatial_channels': list(MIXED_SIZE_SPATIAL_CHANNELS),
        'component_count': component_count,
        'macro_count': macro_count,
        'standard_cell_count': standard_cell_count,
        'full_net_count': full_net_count,
        'full_net_pin_count': full_net_pin_count,
        'macro_def_fixed_record_count_range': [
            min(macro_def_fixed_record_counts)
                if macro_def_fixed_record_counts else None,
            max(macro_def_fixed_record_counts)
                if macro_def_fixed_record_counts else None,
        ],
        'macro_position_unique_counts':
            macro_position_unique_counts,
        'spatial_channel_unique_counts': channel_unique_counts,
        'spatial_channel_ranges': channel_ranges,
        'label_unique_counts': unique_labels,
        'unique_tensor_hash_count': len(set(tensor_hashes)),
        'forward_shape': forward_shape,
        'checks': checks,
        'errors': errors,
        'samples': rows,
        'snapshot_change_detected_early':
            snapshot_change_detected_early,
        'passed': all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--benchmark_root', required=True)
    parser.add_argument('--circuits', nargs='*')
    parser.add_argument(
        '--expected_count', action='append', default=[],
        help='Require an exact circuit=count input snapshot. May be repeated.')
    parser.add_argument(
        '--expected_signature', action='append', default=[],
        help='Require circuit=SHA256 for the exact sorted label filenames. '
             'May be repeated.')
    parser.add_argument(
        '--content_audit', action='append', default=[],
        help='Use the exact inventory in circuit=passing-content-report. '
             'Append-only labels published later are ignored.')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    root = os.path.abspath(os.path.expanduser(args.root))
    benchmark_root = os.path.abspath(
        os.path.expanduser(args.benchmark_root))
    expected_counts = {}
    for item in args.expected_count:
        try:
            circuit, count_text = item.split('=', 1)
            count = int(count_text)
        except (TypeError, ValueError):
            parser.error(
                f'--expected_count must use circuit=count: {item!r}')
        if not circuit or count < 1 or circuit in expected_counts:
            parser.error(f'invalid/duplicate --expected_count: {item!r}')
        expected_counts[circuit] = count
    expected_signatures = {}
    for item in args.expected_signature:
        try:
            circuit, signature = item.split('=', 1)
        except (TypeError, ValueError):
            parser.error(
                f'--expected_signature must use circuit=SHA256: {item!r}')
        if (
            not circuit
            or not re.fullmatch(r'[0-9a-f]{64}', signature)
            or circuit in expected_signatures
        ):
            parser.error(f'invalid/duplicate --expected_signature: {item!r}')
        expected_signatures[circuit] = signature
    if set(expected_counts) != set(expected_signatures):
        parser.error(
            '--expected_count and --expected_signature circuits must match')
    content_audit_paths = {}
    for item in args.content_audit:
        circuit, separator, path = item.partition('=')
        if not separator or not circuit or not path or circuit in content_audit_paths:
            parser.error(
                '--content_audit must use unique circuit=path entries: '
                f'{item!r}')
        content_audit_paths[circuit] = os.path.abspath(
            os.path.expanduser(path))
    circuits = args.circuits
    if not circuits:
        circuits = sorted(
            name for name in os.listdir(root)
            if len(label_names(os.path.join(root, name))) >= 2)
    if expected_counts and set(circuits) != set(expected_counts):
        parser.error(
            '--expected_count circuits must exactly match audited circuits')
    if content_audit_paths and set(circuits) != set(content_audit_paths):
        parser.error('--content_audit circuits must exactly match audited circuits')
    content_audit_label_signatures = {}
    started_names = {}
    for circuit in circuits:
        if circuit in content_audit_paths:
            if circuit not in expected_counts:
                parser.error(
                    '--content_audit requires matching --expected_count and '
                    '--expected_signature entries')
            names, content_signature = content_audit_names(
                content_audit_paths[circuit], circuit,
                expected_counts[circuit], expected_signatures[circuit])
            started_names[circuit] = names
            content_audit_label_signatures[circuit] = content_signature
        else:
            started_names[circuit] = label_names(
                os.path.join(root, circuit))
    started_signatures = {
        circuit: label_name_sha256(names)
        for circuit, names in started_names.items()
    }
    started_label_content_signatures = {
        circuit: label_content_sha256(
            os.path.join(root, circuit, 'grt_jsons'), names)
        for circuit, names in started_names.items()
    }
    started_fingerprints = {
        circuit: label_file_fingerprints(
            os.path.join(root, circuit), names)
        for circuit, names in started_names.items()
    }
    content_audits_match_start = (
        not content_audit_paths
        or content_audit_label_signatures
            == started_label_content_signatures)
    results = {}
    for circuit in circuits:
        circuit_dir = os.path.join(root, circuit)
        expected_names = started_names[circuit]
        results[circuit] = audit_circuit(
            circuit_dir,
            os.path.join(benchmark_root, circuit),
            expected_names,
            snapshot_guard=lambda directory=circuit_dir,
                    fingerprints=started_fingerprints[circuit]: (
                        label_files_match_fingerprints(
                            directory, fingerprints)))
    live_ended_names = {
        circuit: label_names(os.path.join(root, circuit))
        for circuit in circuits
    }
    ended_names = {
        circuit: [
            name for name in started_names[circuit]
            if name in set(live_ended_names[circuit])
        ]
        for circuit in circuits
    }
    ended_label_content_signatures = {}
    for circuit, names in ended_names.items():
        try:
            ended_label_content_signatures[circuit] = (
                label_content_sha256(
                    os.path.join(root, circuit, 'grt_jsons'),
                    started_names[circuit])
                if names == started_names[circuit] else None)
        except (OSError, RuntimeError):
            ended_label_content_signatures[circuit] = None
    snapshot_stable = (
        started_names == ended_names
        and started_label_content_signatures
            == ended_label_content_signatures)
    checks = {
        'all_circuits_pass': all(
            result['passed'] for result in results.values()),
        'expected_counts_match_start': (
            not expected_counts
            or {
                circuit: len(names)
                for circuit, names in started_names.items()
            } == expected_counts),
        'expected_signatures_match_start': (
            not expected_signatures
            or started_signatures == expected_signatures),
        'snapshot_stable': snapshot_stable,
        'audited_label_files_unchanged': snapshot_stable,
        'content_audits_match_tensor_start': content_audits_match_start,
    }
    report = {
        'generated_at_utc': datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        'root': root,
        'benchmark_root': benchmark_root,
        'expected_counts': expected_counts,
        'expected_signatures': expected_signatures,
        'started_counts': {
            circuit: len(names)
            for circuit, names in started_names.items()
        },
        'started_signatures': started_signatures,
        'started_label_content_signatures':
            started_label_content_signatures,
        'ended_counts': {
            circuit: len(names)
            for circuit, names in ended_names.items()
        },
        'ended_label_content_signatures':
            ended_label_content_signatures,
        'live_ended_counts': {
            circuit: len(names)
            for circuit, names in live_ended_names.items()
        },
        'live_ended_signatures': {
            circuit: label_name_sha256(names)
            for circuit, names in live_ended_names.items()
        },
        'content_audit_sources': content_audit_paths,
        'snapshot_stable': snapshot_stable,
        'circuits': results,
        'checks': checks,
        'passed': all(checks.values()),
    }
    output = args.output or os.path.join(
        root, 'live_tensor_audit.current.json')
    temporary = f'{output}.tmp.{os.getpid()}'
    with open(temporary, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    # ``output`` is the durable last-known-good checkpoint consumed by
    # status tooling. A label may be published while this read-only audit is
    # running; preserve that failed/unstable attempt for diagnosis without
    # replacing the previous passing checkpoint.
    published_output = (
        output if report['passed'] else f'{output}.last_failed.json')
    os.replace(temporary, published_output)
    print(json.dumps({
        'report_path': published_output,
        'started_counts': report['started_counts'],
        'ended_counts': report['ended_counts'],
        'snapshot_stable': snapshot_stable,
        'circuits': {
            circuit: {
                'sample_count': result['sample_count'],
                'node_shape': result['node_shape'],
                'spatial_shape': result['spatial_shape'],
                'label_shape': result['label_shape'],
                'unique_tensor_hash_count':
                    result['unique_tensor_hash_count'],
                'forward_shape': result['forward_shape'],
                'snapshot_change_detected_early':
                    result['snapshot_change_detected_early'],
                'checks': result['checks'],
                'passed': result['passed'],
            }
            for circuit, result in results.items()
        },
        'passed': report['passed'],
    }, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
