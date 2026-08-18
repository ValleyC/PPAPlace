#!/usr/bin/env python3
"""Seal a missing raw Yosys log into a legacy shared-synthesis artifact.

This is an evidence-preserving migration for fidelity sweeps created before
``_shared_synthesis/1_1_yosys.log`` was part of the shared manifest.  It only
accepts a migration when every completed configuration log and the live shared
synthesis log are byte-identical.  The original manifest and an operator proof
are retained under the reproduction provenance directory.
"""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_json(path, value, mode=0o444):
    directory = os.path.dirname(path)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f'.{os.path.basename(path)}.', suffix='.tmp',
        dir=directory, text=True)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
        fsync_directory(directory)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def exclusive_json(path, value, mode=0o444):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        raise
    fsync_directory(os.path.dirname(path))


def exclusive_bytes(path, value, mode=0o444):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        raise
    fsync_directory(os.path.dirname(path))


def verify_manifest_files(root, manifest):
    files = manifest.get('files')
    if not isinstance(files, dict) or not files:
        raise ValueError('shared-synthesis manifest has no file inventory')
    for name, metadata in files.items():
        path = os.path.join(root, name)
        if (
            not isinstance(metadata, dict)
            or not os.path.isfile(path)
            or os.path.getsize(path) != metadata.get('bytes')
            or sha256(path) != metadata.get('sha256')
        ):
            raise ValueError(f'manifest inventory mismatch: {name}')


def completed_config_logs(circuit_root):
    found = {}
    for name in sorted(os.listdir(circuit_root)):
        path = os.path.join(circuit_root, name, 'logs', '1_1_yosys.log')
        if name.startswith('wt_') and os.path.isfile(path):
            found[name] = {
                'path': path,
                'bytes': os.path.getsize(path),
                'sha256': sha256(path),
            }
    if not found:
        raise ValueError('no completed configuration synthesis logs found')
    return found


def migrate(args):
    artifact_root = os.path.abspath(os.path.expanduser(args.artifact_root))
    provenance_root = os.path.abspath(os.path.expanduser(
        args.provenance_root))
    circuit_root = os.path.join(artifact_root, args.circuit)
    shared_root = os.path.join(circuit_root, '_shared_synthesis')
    manifest_path = os.path.join(shared_root, 'manifest.json')
    destination = os.path.join(shared_root, '1_1_yosys.log')
    source = os.path.join(
        circuit_root, args.source_config, 'logs', '1_1_yosys.log')
    runtime_log = os.path.abspath(os.path.expanduser(args.runtime_log))
    os.makedirs(os.path.join(provenance_root, 'history'), exist_ok=True)
    lock_root = os.path.join(provenance_root, '.locks')
    os.makedirs(lock_root, exist_ok=True)

    lock_path = os.path.join(
        lock_root, f'{args.circuit}_shared_synthesis_raw_log.lock')
    with open(lock_path, 'a+', encoding='utf-8') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        manifest_bytes = open(manifest_path, 'rb').read()
        manifest = json.loads(manifest_bytes)
        if (
            manifest.get('status') != 'success'
            or manifest.get('scope') != 'shared_synthesis'
            or manifest.get('circuit') != args.circuit
        ):
            raise ValueError('shared-synthesis manifest identity is invalid')
        verify_manifest_files(shared_root, manifest)
        if '1_1_yosys.log' in manifest.get('files', {}):
            raise ValueError('raw Yosys log is already present in manifest')
        if os.path.lexists(destination):
            raise ValueError('unmanifested shared raw Yosys log already exists')
        if not os.path.isfile(source) or not os.path.isfile(runtime_log):
            raise ValueError('source or live shared-synthesis log is missing')

        config_logs = completed_config_logs(circuit_root)
        common_hashes = {item['sha256'] for item in config_logs.values()}
        source_hash = sha256(source)
        runtime_hash = sha256(runtime_log)
        if (
            len(common_hashes) != 1
            or common_hashes != {source_hash}
            or runtime_hash != source_hash
        ):
            raise ValueError(
                'completed, source, and live synthesis logs are not identical')

        timestamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        iso_timestamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        pre_hash = hashlib.sha256(manifest_bytes).hexdigest()
        archive_name = (
            f'{args.circuit}_shared_synthesis_manifest_pre_raw_log_'
            f'{timestamp}_{pre_hash}.json')
        archive_path = os.path.join(
            provenance_root, 'history', archive_name)
        exclusive_bytes(archive_path, manifest_bytes)
        if sha256(archive_path) != pre_hash:
            raise ValueError('archived manifest is not byte-identical')

        temporary_link = os.path.join(
            shared_root, f'.1_1_yosys.log.{os.getpid()}.tmp')
        os.link(source, temporary_link)
        os.replace(temporary_link, destination)
        fsync_directory(shared_root)
        samefile = os.path.samefile(source, destination)
        if not samefile or sha256(destination) != source_hash:
            raise ValueError('shared raw log hard-link verification failed')

        updated = dict(manifest)
        updated['files'] = dict(manifest['files'])
        updated['files']['1_1_yosys.log'] = {
            'bytes': os.path.getsize(destination),
            'sha256': source_hash,
        }
        extensions = list(manifest.get('provenance_extensions', []))
        extensions.append({
            'action': 'seal_raw_shared_synthesis_log',
            'archived_manifest': os.path.relpath(
                archive_path, provenance_root),
            'completed_configuration_logs_verified': len(config_logs),
            'extended_at': iso_timestamp,
            'pre_manifest_sha256': pre_hash,
            'source_config': args.source_config,
            'source_log_sha256': source_hash,
        })
        updated['provenance_extensions'] = extensions
        atomic_json(manifest_path, updated)
        verify_manifest_files(shared_root, updated)
        post_hash = sha256(manifest_path)

        validator_command = [
            sys.executable, os.path.abspath(args.validator),
            '--artifact_root', artifact_root,
            '--circuit', args.circuit,
            '--config', args.source_config,
            '--require_manifest',
        ]
        validator = subprocess.run(
            validator_command, check=False, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if validator.returncode:
            raise ValueError(
                'post-extension artifact validation failed:\n'
                + validator.stdout)

        proof = {
            'action': 'seal_raw_shared_synthesis_log',
            'all_checks_passed': True,
            'artifact_root': artifact_root,
            'archive': {
                'path': archive_path,
                'sha256': sha256(archive_path),
            },
            'circuit': args.circuit,
            'completed_configuration_logs': {
                name: {
                    'bytes': item['bytes'],
                    'sha256': item['sha256'],
                }
                for name, item in config_logs.items()
            },
            'completed_configuration_logs_verified': len(config_logs),
            'destination': {
                'path': destination,
                'same_inode_as_source': samefile,
                'sha256': sha256(destination),
            },
            'extended_at': iso_timestamp,
            'manifest': {
                'post_sha256': post_hash,
                'pre_sha256': pre_hash,
            },
            'runtime_log': {
                'path': runtime_log,
                'sha256': runtime_hash,
            },
            'source': {
                'config': args.source_config,
                'path': source,
                'sha256': source_hash,
            },
            'validator': {
                'command': validator_command,
                'output': validator.stdout,
                'returncode': validator.returncode,
            },
        }
        proof_name = (
            f'operator_{args.circuit}_shared_synthesis_raw_log_'
            f'{timestamp}_{post_hash}.json')
        proof_path = os.path.join(provenance_root, proof_name)
        exclusive_json(proof_path, proof)
        return {
            'manifest_sha256': post_hash,
            'operator_proof': proof_path,
            'operator_proof_sha256': sha256(proof_path),
            'raw_log_sha256': source_hash,
            'verified_configuration_logs': len(config_logs),
        }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact_root', required=True)
    parser.add_argument('--circuit', required=True)
    parser.add_argument('--source_config', required=True)
    parser.add_argument('--runtime_log', required=True)
    parser.add_argument('--provenance_root', required=True)
    parser.add_argument('--validator', required=True)
    return parser.parse_args()


if __name__ == '__main__':
    try:
        print(json.dumps(migrate(parse_args()), indent=2, sort_keys=True))
    except Exception as error:
        print(f'ERROR: {error}', file=sys.stderr)
        raise SystemExit(1)
