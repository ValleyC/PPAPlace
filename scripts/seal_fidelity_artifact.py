#!/usr/bin/env python3
"""Recover and seal a completed fidelity artifact after validator repair."""

import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from scripts.audit_reproduction import fidelity_config_args, fidelity_flow_args
from scripts.validate_fidelity_artifact import validate


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, payload):
    temporary = f'{path}.tmp.{os.getpid()}'
    try:
        with open(temporary, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.remove(temporary)
        except FileNotFoundError:
            pass


def hashed_files(root):
    files = {}
    manifest_name = 'manifest.json'
    for base, _, names in os.walk(root):
        for name in names:
            if (
                name == manifest_name
                or name.startswith(manifest_name + '.tmp.')
            ):
                continue
            path = os.path.join(base, name)
            files[os.path.relpath(path, root)] = {
                'bytes': os.path.getsize(path),
                'sha256': sha256(path),
            }
    return files


def recoverable_failure(root):
    failed_path = os.path.join(root, 'failed_stage.txt')
    validation_path = os.path.join(root, 'artifact_validation.json')
    with open(failed_path, encoding='utf-8') as stream:
        failed_stage = stream.read().strip()
    with open(validation_path, encoding='utf-8') as stream:
        validation = json.load(stream)
    if (
        failed_stage != 'artifact_validation'
        or validation.get('passed') is not False
        or validation.get('error')
            != 'ValueError: flow sequence validation failed'
    ):
        raise ValueError(
            'artifact is not the exact shared-floorplan validator '
            'false-negative eligible for recovery')
    return {
        'failed_stage': failed_stage,
        'failed_stage_sha256': sha256(failed_path),
        'artifact_validation': validation,
        'artifact_validation_sha256': sha256(validation_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact_root', required=True)
    parser.add_argument('--circuit', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--design_key', required=True)
    parser.add_argument('--design_nickname', required=True)
    parser.add_argument('--flow_variant', required=True)
    args = parser.parse_args()

    artifact_root = os.path.abspath(os.path.expanduser(
        args.artifact_root))
    root = os.path.join(artifact_root, args.circuit, args.config)
    manifest_path = os.path.join(root, 'manifest.json')
    if os.path.exists(manifest_path):
        raise FileExistsError(
            f'refusing to replace existing manifest: {manifest_path}')

    prior_failure = recoverable_failure(root)
    validation_args = SimpleNamespace(
        artifact_root=artifact_root,
        circuit=args.circuit,
        config=args.config,
        require_manifest=False,
    )
    validation = validate(validation_args)
    if (
        validation.get('passed') is not True
        or validation.get('shared_floorplan_base_used') is not True
        or validation.get('shared_floorplan_base_valid') is not True
    ):
        raise ValueError(
            'repaired validator did not prove sealed shared-base reuse')

    repo_root = os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..'))
    validator_path = os.path.join(
        repo_root, 'scripts', 'validate_fidelity_artifact.py')
    audit_path = os.path.join(
        repo_root, 'scripts', 'audit_reproduction.py')
    base_manifest_path = os.path.join(
        artifact_root, args.circuit,
        '_shared_floorplan_base', 'base_manifest.json')
    correction = {
        'status': 'recovered_after_validator_false_negative',
        'recovered_at_utc': datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        'circuit': args.circuit,
        'config': args.config,
        'reason': (
            'the routed flow reused the sealed invariant 2_1/2_2 '
            'floorplan base, while the former validator required a '
            'per-configuration Running floorplan.tcl marker'),
        'prior_failure': prior_failure,
        'repaired_validation': validation,
        'source_sha256': {
            'scripts/audit_reproduction.py': sha256(audit_path),
            'scripts/validate_fidelity_artifact.py':
                sha256(validator_path),
        },
        'shared_floorplan_base_manifest': {
            'path': base_manifest_path,
            'bytes': os.path.getsize(base_manifest_path),
            'sha256': sha256(base_manifest_path),
        },
        'flow_log_sha256': sha256(os.path.join(root, 'flow.log')),
    }
    correction_path = os.path.join(
        root, 'operator_validation_recovery.json')
    atomic_json(correction_path, correction)
    atomic_json(os.path.join(root, 'artifact_validation.json'), validation)
    os.remove(os.path.join(root, 'failed_stage.txt'))

    manifest = {
        'status': 'success',
        'circuit': args.circuit,
        'config': args.config,
        'design_key': args.design_key,
        'design_nickname': args.design_nickname,
        'flow_variant': args.flow_variant,
        'make_args': fidelity_config_args(
            args.circuit, args.config),
        'flow_args': fidelity_flow_args(args.circuit, args.config),
        'completed_at': time.strftime(
            '%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'files': hashed_files(root),
        'operator_recovery':
            'operator_validation_recovery.json',
    }
    atomic_json(manifest_path, manifest)
    try:
        final_validation = validate(SimpleNamespace(
            artifact_root=artifact_root,
            circuit=args.circuit,
            config=args.config,
            require_manifest=True,
        ))
    except BaseException:
        os.remove(manifest_path)
        raise

    print(json.dumps({
        'status': 'sealed',
        'manifest_path': manifest_path,
        'manifest_sha256': sha256(manifest_path),
        'operator_recovery_sha256': sha256(correction_path),
        'validation': final_validation,
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
