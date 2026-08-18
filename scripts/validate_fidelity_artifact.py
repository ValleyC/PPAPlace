#!/usr/bin/env python3
"""Validate one label-fidelity artifact before accepting or reusing it."""

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from scripts.audit_live_fidelity import manifest_files_valid
from scripts.audit_reproduction import (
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
)


def load_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def shared_synthesis_files(artifact_root, circuit):
    root = os.path.join(artifact_root, circuit, '_shared_synthesis')
    manifest = load_json(os.path.join(root, 'manifest.json'))
    files = manifest.get('files', {})
    required = {
        '1_synth.v', '1_synth.sdc', 'clock_period.txt',
        '1_1_yosys.log',
    }
    if (
        manifest.get('status') != 'success'
        or manifest.get('scope') != 'shared_synthesis'
        or manifest.get('circuit') != circuit
        or not required.issubset(files)
    ):
        raise ValueError('sealed shared synthesis manifest is invalid')
    for name, metadata in files.items():
        path = os.path.join(root, name)
        if (
            not os.path.isfile(path)
            or os.path.getsize(path) != metadata.get('bytes')
            or sha256(path) != metadata.get('sha256')
        ):
            raise ValueError(
                f'sealed shared synthesis file is invalid: {name}')
    return files


def validate(args):
    if args.config not in FIDELITY_CONFIGS:
        raise ValueError(f'unknown fidelity configuration: {args.config}')
    artifact_root = os.path.abspath(os.path.expanduser(
        args.artifact_root))
    config_root = os.path.join(
        artifact_root, args.circuit, args.config)
    expected_args = fidelity_config_args(args.circuit, args.config)
    expected_flow_args = fidelity_flow_args(args.circuit, args.config)
    required_files = fidelity_required_files(args.circuit, args.config)
    shared_files = shared_synthesis_files(
        artifact_root, args.circuit)
    shared_synthesis_log_sha256 = shared_files[
        '1_1_yosys.log']['sha256']

    missing = [
        name for name in required_files
        if not os.path.isfile(os.path.join(config_root, name))
        or os.path.getsize(os.path.join(config_root, name)) == 0
    ]
    if missing:
        raise ValueError(f'missing/empty required artifacts: {missing}')

    with open(os.path.join(config_root, 'make_args.txt'),
              encoding='utf-8') as stream:
        recorded_args = stream.read().split()
    if recorded_args != expected_args:
        raise ValueError(
            f'make arguments mismatch: {recorded_args} != {expected_args}')
    flow_args_path = os.path.join(config_root, 'flow_args.txt')
    if os.path.isfile(flow_args_path):
        with open(flow_args_path, encoding='utf-8') as stream:
            recorded_flow_args = stream.read().split()
    else:
        recorded_flow_args = []
    if recorded_flow_args != expected_flow_args:
        raise ValueError(
            'downstream flow arguments mismatch: '
            f'{recorded_flow_args} != {expected_flow_args}')

    if args.require_manifest:
        manifest = load_json(os.path.join(config_root, 'manifest.json'))
        if (
            manifest.get('status') != 'success'
            or manifest.get('circuit') != args.circuit
            or manifest.get('config') != args.config
            or manifest.get('make_args') != expected_args
            or manifest.get('flow_args', []) != expected_flow_args
        ):
            raise ValueError('success manifest identity/arguments mismatch')
        if not manifest_files_valid(
                config_root, manifest, args.circuit, args.config):
            raise ValueError('manifest file size/hash validation failed')
        if not synthesis_log_matches_shared(manifest, shared_files):
            raise ValueError(
                'manifest synthesis log differs from sealed shared synthesis')
    elif (
        sha256(os.path.join(
            config_root, 'logs', '1_1_yosys.log'))
        != shared_synthesis_log_sha256
    ):
        raise ValueError(
            'configuration synthesis log differs from sealed shared synthesis')

    if not valid_fidelity_timing(os.path.join(
            config_root, 'stage_times.tsv')):
        raise ValueError('stage timing validation failed')
    if not valid_fidelity_stage_labels(config_root):
        raise ValueError('stage-label/flow-error validation failed')

    flow_path = os.path.join(config_root, 'flow.log')
    with open(flow_path, encoding='utf-8') as stream:
        flow_log = stream.read()
    shared_floorplan_base = valid_fidelity_shared_floorplan_base(
        os.path.join(
            os.path.abspath(os.path.expanduser(args.artifact_root)),
            args.circuit),
        args.circuit)
    if (
        not valid_fidelity_flow_log(
            flow_log, args.circuit, args.config,
            shared_floorplan_base=shared_floorplan_base)
        or flow_log.count('Running global_route.tcl') != 1
        or '] drt -> route' not in flow_log
        or not valid_fidelity_flow_args(
            flow_log, args.circuit, args.config)
    ):
        raise ValueError('flow sequence validation failed')
    if not valid_rtlmp_effective_weights(
        os.path.join(config_root, 'logs', '2_3_floorplan_macro.log'),
        args.circuit, args.config
    ):
        raise ValueError('effective RTLMP weights mismatch')

    screen_path = os.path.join(
        os.path.dirname(os.path.abspath(
            os.path.expanduser(args.artifact_root))),
        'screens', f'{args.circuit}_production20',
        'screen_manifest.json')
    screen = load_json(screen_path)
    if screen.get('passed') is not True:
        raise ValueError('production screen is not sealed as passing')
    screen_rows = [
        row for row in screen.get('candidates', [])
        if row.get('config') == args.config
    ]
    if len(screen_rows) != 1:
        raise ValueError('configuration missing/duplicated in screen')
    screen_row = screen_rows[0]
    if screen_row.get('make_args') != expected_args:
        raise ValueError('screen make arguments mismatch')

    circuit_data = load_fidelity_circuit_data(args.circuit)
    metrics = fidelity_placement_metrics(
        os.path.join(config_root, 'final.def'), circuit_data)
    if (
        metrics['macro_placement_sha256']
            != screen_row.get('macro_placement_sha256')
        or metrics['macro_position_sha256']
            != screen_row.get('macro_position_sha256')
    ):
        raise ValueError('routed macro placement differs from screen')
    return {
        'artifact_root': config_root,
        'circuit': args.circuit,
        'config': args.config,
        'flow_args': expected_flow_args,
        'require_manifest': args.require_manifest,
        'required_file_count': len(required_files),
        'shared_floorplan_base_valid': shared_floorplan_base,
        'shared_floorplan_base_used': (
            flow_log.count(
                'Running floorplan.tcl, stage 2_1_floorplan') == 0),
        'shared_synthesis_log_sha256':
            shared_synthesis_log_sha256,
        'macro_placement_sha256':
            metrics['macro_placement_sha256'],
        'macro_position_sha256':
            metrics['macro_position_sha256'],
        'passed': True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact_root', required=True)
    parser.add_argument('--circuit', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--require_manifest', action='store_true')
    args = parser.parse_args()
    try:
        result = validate(args)
    except Exception as exc:
        result = {
            'artifact_root': os.path.abspath(os.path.expanduser(
                os.path.join(
                    args.artifact_root, args.circuit, args.config))),
            'circuit': args.circuit,
            'config': args.config,
            'require_manifest': args.require_manifest,
            'error': f'{type(exc).__name__}: {exc}',
            'passed': False,
        }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
