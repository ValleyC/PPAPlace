#!/usr/bin/env python3
"""Strictly audit every currently completed label-fidelity flow."""

import argparse
import hashlib
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from scripts.audit_reproduction import (
    FIDELITY_CIRCUITS,
    FIDELITY_CONFIGS,
    fidelity_config_args,
    fidelity_flow_args,
    fidelity_placement_metrics,
    fidelity_required_files,
    load_fidelity_circuit_data,
    synthesis_log_matches_shared,
    valid_fidelity_flow_args,
    valid_fidelity_flow_log,
    valid_fidelity_shared_floorplan_base,
    valid_fidelity_stage_labels,
    valid_fidelity_timing,
    valid_rtlmp_effective_weights,
    valid_fidelity_unique_preflight,
)


STAGES = {
    'prects': ('3_5_place_dp.json', 'detailedplace'),
    'cts': ('4_1_cts.json', 'cts'),
    'grt': ('5_1_grt.json', 'globalroute'),
    'drt': ('6_report.json', 'finish'),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def manifest_files_valid(root, manifest, circuit=None, config=None):
    files = manifest.get('files', {})
    required = fidelity_required_files(circuit or '', config)
    if not all(name in files for name in required):
        return False
    return all(
        os.path.isfile(os.path.join(root, name))
        and os.path.getsize(os.path.join(root, name))
            == metadata.get('bytes')
        and sha256(os.path.join(root, name)) == metadata.get('sha256')
        for name, metadata in files.items())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    root = os.path.abspath(os.path.expanduser(args.root))
    output = args.output or os.path.join(
        root, 'label_fidelity', 'live_content_audit.json')

    raw_root = os.path.join(root, 'label_fidelity', 'raw')
    screen_root = os.path.join(root, 'label_fidelity', 'screens')
    results = {}
    incomplete_screens = []
    for screen_name in sorted(os.listdir(screen_root)):
        if not screen_name.endswith('_production20'):
            continue
        circuit = screen_name[:-len('_production20')]
        screen_manifest = os.path.join(
            screen_root, screen_name, 'screen_manifest.json')
        # The screen directory is created before its 20 placements finish.
        # Absence of the atomically written manifest means "in progress", not
        # a malformed completed screen. A present but invalid manifest remains
        # a hard audit failure below.
        if not os.path.isfile(screen_manifest):
            incomplete_screens.append(screen_name)
            continue
        screen = load_json(screen_manifest)
        screen_by_config = {
            row['config']: row for row in screen.get('candidates', [])
        }
        shared_root = os.path.join(
            raw_root, circuit, '_shared_synthesis')
        shared_files = {}
        shared_synthesis_log_sha256 = None
        shared_synthesis_log_valid = False
        try:
            shared = load_json(os.path.join(
                shared_root, 'manifest.json'))
            shared_files = shared.get('files', {})
            shared_log = shared_files.get('1_1_yosys.log', {})
            shared_log_path = os.path.join(
                shared_root, '1_1_yosys.log')
            shared_synthesis_log_sha256 = shared_log.get('sha256')
            shared_synthesis_log_valid = (
                shared.get('status') == 'success'
                and shared.get('circuit') == circuit
                and isinstance(shared_synthesis_log_sha256, str)
                and len(shared_synthesis_log_sha256) == 64
                and os.path.isfile(shared_log_path)
                and os.path.getsize(shared_log_path)
                    == shared_log.get('bytes')
                and sha256(shared_log_path)
                    == shared_synthesis_log_sha256
            )
        except Exception:
            shared_synthesis_log_valid = False
        circuit_data = load_fidelity_circuit_data(circuit)
        shared_floorplan_base_valid = valid_fidelity_shared_floorplan_base(
            os.path.join(raw_root, circuit), circuit)
        shared_floorplan_reused_count = 0
        rows = []
        errors = []
        completed_manifest_count = 0
        stage_values = {stage: [] for stage in STAGES}
        for config in FIDELITY_CONFIGS:
            config_root = os.path.join(raw_root, circuit, config)
            manifest_path = os.path.join(config_root, 'manifest.json')
            if not os.path.isfile(manifest_path):
                continue
            completed_manifest_count += 1
            try:
                manifest = load_json(manifest_path)
                if manifest.get('status') != 'success':
                    raise ValueError(
                        f"manifest status={manifest.get('status')}")
                if os.path.exists(os.path.join(
                        config_root, 'failed_stage.txt')):
                    raise ValueError(
                        'successful flow retains stale failed_stage.txt')
                with open(os.path.join(config_root, 'make_args.txt'),
                          encoding='utf-8') as stream:
                    recorded_args = stream.read().split()
                expected_args = fidelity_config_args(circuit, config)
                expected_flow_args = fidelity_flow_args(circuit, config)
                flow_args_path = os.path.join(
                    config_root, 'flow_args.txt')
                if os.path.isfile(flow_args_path):
                    with open(flow_args_path, encoding='utf-8') as stream:
                        recorded_flow_args = stream.read().split()
                else:
                    recorded_flow_args = []
                if (
                    manifest.get('circuit') != circuit
                    or manifest.get('config') != config
                    or manifest.get('make_args') != expected_args
                    or recorded_args != expected_args
                    or manifest.get('flow_args', [])
                        != expected_flow_args
                    or recorded_flow_args != expected_flow_args
                ):
                    raise ValueError('configuration identity/arguments mismatch')
                if not manifest_files_valid(
                        config_root, manifest, circuit, config):
                    raise ValueError('manifest file size/hash mismatch')
                if not shared_synthesis_log_valid:
                    raise ValueError(
                        'sealed shared synthesis log is missing or invalid')
                if not synthesis_log_matches_shared(
                        manifest, shared_files):
                    raise ValueError(
                        'configuration synthesis log differs from sealed '
                        'shared synthesis')
                if not valid_fidelity_timing(os.path.join(
                        config_root, 'stage_times.tsv')):
                    raise ValueError('invalid stage timing')
                if not valid_fidelity_stage_labels(config_root):
                    raise ValueError('invalid stage labels')
                with open(os.path.join(config_root, 'flow.log'),
                          encoding='utf-8') as stream:
                    flow_log = stream.read()
                shared_floorplan_base_used = (
                    'Running floorplan.tcl, stage 2_1_floorplan'
                    not in flow_log)
                if shared_floorplan_base_used:
                    shared_floorplan_reused_count += 1
                if (
                    not valid_fidelity_flow_log(
                        flow_log, circuit, config,
                        shared_floorplan_base=shared_floorplan_base_valid)
                    or flow_log.count('Running global_route.tcl') != 1
                    or '] drt -> route' not in flow_log
                    or not valid_fidelity_flow_args(
                        flow_log, circuit, config)
                ):
                    raise ValueError('invalid or duplicated flow sequence')
                if not valid_rtlmp_effective_weights(
                    os.path.join(
                        config_root, 'logs',
                        '2_3_floorplan_macro.log'),
                    circuit, config
                ):
                    raise ValueError('effective RTLMP weights mismatch')
                metrics = fidelity_placement_metrics(
                    os.path.join(config_root, 'final.def'), circuit_data)
                screen_row = screen_by_config[config]
                if (
                    metrics['macro_placement_sha256']
                        != screen_row.get('macro_placement_sha256')
                    or metrics['macro_position_sha256']
                        != screen_row.get('macro_position_sha256')
                ):
                    raise ValueError('final placement differs from screen')
                labels = {}
                for stage, (filename, prefix) in STAGES.items():
                    data = load_json(os.path.join(
                        config_root, 'stages', filename))
                    values = (
                        float(data[f'{prefix}__timing__setup__ws']),
                        float(data[f'{prefix}__timing__setup__tns']),
                        float(data[f'{prefix}__power__total']),
                        float(data[f'{prefix}__design__core__area']),
                    )
                    if (
                        not all(math.isfinite(value) for value in values)
                        or values[2] < 0
                        or values[3] <= 0
                    ):
                        raise ValueError(f'invalid {stage} PPA values')
                    stage_values[stage].append(values)
                    labels[stage] = {
                        'WNS': values[0], 'TNS': values[1],
                        'Power': values[2], 'Area': values[3],
                    }
                rows.append({
                    'config': config,
                    'macro_placement_sha256':
                        metrics['macro_placement_sha256'],
                    'macro_position_sha256':
                        metrics['macro_position_sha256'],
                    'synthesis_log_sha256':
                        manifest['files']['logs/1_1_yosys.log']['sha256'],
                    'shared_floorplan_base_used':
                        shared_floorplan_base_used,
                    'labels': labels,
                })
            except Exception as exc:
                errors.append({
                    'config': config,
                    'error': f'{type(exc).__name__}: {exc}',
                })

        stage_content = {}
        for stage, values in stage_values.items():
            unique_counts = {
                'WNS': len({value[0] for value in values}),
                'TNS': len({value[1] for value in values}),
                'Power': len({value[2] for value in values}),
                'Area': len({value[3] for value in values}),
            }
            stage_content[stage] = {
                'sample_count': len(values),
                'unique_ppa_vector_count': len({
                    value[:3] for value in values}),
                'unique_area_count': unique_counts['Area'],
                'unique_counts': unique_counts,
            }
        comparison_ready = len(rows) >= 2
        synthesis_log_hashes = sorted({
            row['synthesis_log_sha256'] for row in rows
        })
        checks = {
            'unique_placement_preflight': (
                valid_fidelity_unique_preflight(root, circuit)),
            'no_invalid_complete_flows': not errors,
            'shared_synthesis_log_valid_for_completed_flows': (
                completed_manifest_count == 0
                or shared_synthesis_log_valid),
            'completed_flows_match_shared_synthesis': (
                not rows
                or synthesis_log_hashes
                    == [shared_synthesis_log_sha256]),
            'shared_floorplan_base_valid_for_reused_flows': (
                shared_floorplan_reused_count == 0
                or shared_floorplan_base_valid),
            'unique_completed_config_ids': (
                len({row['config'] for row in rows}) == len(rows)),
            'unique_completed_macro_placements': (
                len({row['macro_placement_sha256'] for row in rows})
                == len(rows)),
            'unique_completed_model_positions': (
                len({row['macro_position_sha256'] for row in rows})
                == len(rows)),
            'completed_stage_content_valid': all(
                row['sample_count'] == len(rows)
                and (
                    (len(rows) == 0
                     and row['unique_ppa_vector_count'] == 0
                     and row['unique_area_count'] == 0)
                    or
                    (len(rows) > 0
                     and row['unique_ppa_vector_count'] >= 1
                     and row['unique_area_count'] == 1)
                )
                for row in stage_content.values()),
            'stage_ppa_not_collapsed_and_area_fixed': all(
                not comparison_ready
                or (
                    row['sample_count'] == len(rows)
                    and row['unique_ppa_vector_count'] > 1
                    and row['unique_area_count'] == 1
                    and all(
                        row['unique_counts'][key] > 1
                        for key in ('WNS', 'TNS', 'Power'))
                )
                for row in stage_content.values()),
        }
        results[circuit] = {
            'completed_flow_count': len(rows),
            'completed_manifest_count': completed_manifest_count,
            'comparison_ready': comparison_ready,
            'shared_synthesis_log_sha256':
                shared_synthesis_log_sha256,
            'shared_floorplan_base_valid':
                shared_floorplan_base_valid,
            'shared_floorplan_reused_count':
                shared_floorplan_reused_count,
            'synthesis_log_hashes': synthesis_log_hashes,
            'stage_content': stage_content,
            'checks': checks,
            'errors': errors,
            'flows': rows,
            'passed': all(checks.values()),
        }

    completed_flow_count = sum(
        item['completed_flow_count'] for item in results.values())
    content_passed = bool(results) and all(
        item['passed'] for item in results.values())
    expected_circuits = set(FIDELITY_CIRCUITS)
    missing_screen_circuits = sorted(expected_circuits - set(results))
    expected_flow_count = (
        len(FIDELITY_CIRCUITS) * len(FIDELITY_CONFIGS))
    corpus_complete = (
        content_passed
        and not incomplete_screens
        and not missing_screen_circuits
        and completed_flow_count == expected_flow_count
        and all(
            item['completed_flow_count'] == len(FIDELITY_CONFIGS)
            for item in results.values()))
    status = (
        'complete' if corpus_complete
        else 'partial_valid' if content_passed
        else 'invalid')
    report = {
        'root': root,
        'circuits': results,
        'expected_circuit_count': len(FIDELITY_CIRCUITS),
        'observed_screen_circuit_count': len(results),
        'expected_flow_count': expected_flow_count,
        'completed_flow_count': completed_flow_count,
        'incomplete_screen_directories': incomplete_screens,
        'missing_screen_circuits': missing_screen_circuits,
        'content_passed': content_passed,
        'corpus_complete': corpus_complete,
        'status': status,
        # Backward-compatible live-content result. Final corpus consumers
        # must require status=complete and corpus_complete=true (the strict
        # reproduction auditor independently enforces exact 10x20 totals).
        'passed': content_passed,
    }
    temporary = output + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
    os.replace(temporary, output)
    print(json.dumps({
        'status': report['status'],
        'content_passed': report['content_passed'],
        'corpus_complete': report['corpus_complete'],
        'expected_flow_count': report['expected_flow_count'],
        'completed_flow_count': report['completed_flow_count'],
        'incomplete_screen_directories': incomplete_screens,
        'missing_screen_circuits': missing_screen_circuits,
        'circuits': {
            circuit: {
                'completed_flow_count': item['completed_flow_count'],
                'comparison_ready': item['comparison_ready'],
                'stage_content': item['stage_content'],
                'checks': item['checks'],
                'passed': item['passed'],
            }
            for circuit, item in results.items()
        },
        'passed': report['passed'],
    }, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
