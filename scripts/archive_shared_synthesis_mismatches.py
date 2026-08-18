#!/usr/bin/env python3
"""Atomically preserve fidelity artifacts rejected by shared-synthesis drift."""

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import uuid
from pathlib import Path


SAFE_NAME_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')
SYNTHESIS_LOG_KEY = 'logs/1_1_yosys.log'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def require_nonempty_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f'missing or empty required file: {path}')


def load_json(path):
    require_nonempty_file(path)
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def regular_files(root):
    files = []
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'archive source contains a symlink: {path}')
        if path.is_file():
            files.append(path)
        elif not path.is_dir():
            raise ValueError(f'archive source is not regular: {path}')
    if not files:
        raise ValueError(f'archive source contains no files: {root}')
    return files


def artifact_file_snapshot(root):
    snapshot = {}
    for path in regular_files(root):
        relative = path.relative_to(root).as_posix()
        path_stat = path.stat()
        snapshot[relative] = {
            'bytes': path_stat.st_size,
            'device': path_stat.st_dev,
            'inode': path_stat.st_ino,
            'mode': stat.S_IMODE(path_stat.st_mode),
            'sha256': sha256(path),
        }
    return snapshot


def make_archive_tree(source, destination, snapshot):
    destination.mkdir()
    for relative, evidence in snapshot.items():
        source_path = source / relative
        destination_path = destination / relative
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        os.link(source_path, destination_path)
        archived_stat = destination_path.stat()
        if (
            archived_stat.st_dev != evidence['device']
            or archived_stat.st_ino != evidence['inode']
            or archived_stat.st_size != evidence['bytes']
        ):
            raise RuntimeError(
                f'hard-link verification failed: {destination_path}')
        destination_path.chmod(0o444)


def make_tree_read_only(root):
    directories = sorted(
        (path for path in root.rglob('*') if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for directory in directories:
        directory.chmod(0o555)
    root.chmod(0o555)


def make_tree_writable(root):
    if not root.exists():
        return
    root.chmod(0o755)
    for path in root.rglob('*'):
        if path.is_dir():
            path.chmod(0o755)
        elif path.is_file():
            path.chmod(0o644)


def content_identity(snapshot):
    return {
        relative: {
            key: evidence[key]
            for key in ('bytes', 'device', 'inode', 'sha256')
        }
        for relative, evidence in snapshot.items()
    }


def archive_shared_synthesis_mismatches(
        artifact_root, circuit, configs, output):
    artifact_root = Path(artifact_root).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    configs = list(configs)
    if SAFE_NAME_RE.fullmatch(circuit) is None:
        raise ValueError(f'unsafe circuit name: {circuit!r}')
    if (
        not configs
        or len(configs) != len(set(configs))
        or any(SAFE_NAME_RE.fullmatch(config) is None for config in configs)
    ):
        raise ValueError('configs must be nonempty, unique, safe names')
    if output.exists():
        raise FileExistsError(f'archive already exists: {output}')

    circuit_root = artifact_root / circuit
    shared_root = circuit_root / '_shared_synthesis'
    shared_manifest_path = shared_root / 'manifest.json'
    shared_log_path = shared_root / '1_1_yosys.log'
    shared_manifest = load_json(shared_manifest_path)
    require_nonempty_file(shared_log_path)
    shared_log_sha256 = sha256(shared_log_path)
    recorded_shared_sha256 = (
        shared_manifest.get('files', {})
        .get('1_1_yosys.log', {})
        .get('sha256')
    )
    if (
        shared_manifest.get('status') != 'success'
        or shared_manifest.get('circuit') != circuit
        or recorded_shared_sha256 != shared_log_sha256
    ):
        raise ValueError('sealed shared-synthesis manifest is invalid')

    source_rows = {}
    for config in configs:
        source = circuit_root / config
        manifest_path = source / 'manifest.json'
        manifest = load_json(manifest_path)
        recorded_config_sha256 = (
            manifest.get('files', {})
            .get(SYNTHESIS_LOG_KEY, {})
            .get('sha256')
        )
        if (
            manifest.get('status') != 'success'
            or manifest.get('circuit') != circuit
            or manifest.get('config') != config
        ):
            raise ValueError(f'{config}: source manifest identity is invalid')
        if not recorded_config_sha256:
            raise ValueError(
                f'{config}: source manifest lacks {SYNTHESIS_LOG_KEY}')
        if recorded_config_sha256 == shared_log_sha256:
            raise ValueError(
                f'{config}: artifact does not have a synthesis mismatch')
        snapshot = artifact_file_snapshot(source)
        source_rows[config] = {
            'source': source,
            'manifest_sha256': sha256(manifest_path),
            'recorded_synthesis_log_sha256': recorded_config_sha256,
            'snapshot': snapshot,
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.parent / (
        f'.{output.name}.inprogress-{os.getpid()}-{uuid.uuid4().hex}')
    temporary.mkdir()
    try:
        artifacts = {}
        for config in configs:
            row = source_rows[config]
            destination = temporary / config
            make_archive_tree(
                row['source'], destination, row['snapshot'])
            end_snapshot = artifact_file_snapshot(row['source'])
            if (
                content_identity(end_snapshot)
                != content_identity(row['snapshot'])
            ):
                raise RuntimeError(
                    f'{config}: source changed while it was archived')
            artifacts[config] = {
                'source_path': str(row['source']),
                'manifest_sha256': row['manifest_sha256'],
                'recorded_synthesis_log_sha256':
                    row['recorded_synthesis_log_sha256'],
                'shared_synthesis_log_sha256': shared_log_sha256,
                'file_count': len(row['snapshot']),
                'total_bytes': sum(
                    item['bytes'] for item in row['snapshot'].values()),
                'files': row['snapshot'],
            }

        checks = {
            'all_artifact_manifests_identified': True,
            'all_recorded_synthesis_hashes_mismatch_shared_synthesis': True,
            'all_source_snapshots_stable': True,
            'all_source_files_hard_linked': True,
            'sealed_shared_synthesis_manifest_valid': True,
        }
        manifest = {
            'schema_version': 1,
            'archived_at_utc': datetime.datetime.now(
                datetime.timezone.utc).isoformat(),
            'status': 'rejected',
            'passed': all(checks.values()),
            'reason': 'configuration synthesis differs from sealed shared synthesis',
            'circuit': circuit,
            'configs': configs,
            'source_artifact_root': str(artifact_root),
            'shared_synthesis_manifest_path': str(shared_manifest_path),
            'shared_synthesis_manifest_sha256':
                sha256(shared_manifest_path),
            'shared_synthesis_log_sha256': shared_log_sha256,
            'publication': 'atomic_directory_rename',
            'checks': checks,
            'artifacts': artifacts,
        }
        manifest_path = temporary / 'rejection_manifest.json'
        with manifest_path.open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        manifest_path.chmod(0o444)
        make_tree_read_only(temporary)
        os.rename(temporary, output)
    except Exception:
        make_tree_writable(temporary)
        if temporary.exists():
            shutil.rmtree(temporary)
        for row in source_rows.values():
            for relative, evidence in row['snapshot'].items():
                source_path = row['source'] / relative
                if source_path.exists():
                    source_path.chmod(evidence['mode'])
        raise

    return {
        'archive_dir': str(output),
        'manifest_path': str(output / 'rejection_manifest.json'),
        'manifest_sha256': sha256(output / 'rejection_manifest.json'),
        'config_count': len(configs),
        'file_count': sum(
            row['file_count'] for row in artifacts.values()),
        'total_bytes': sum(
            row['total_bytes'] for row in artifacts.values()),
        'checks': checks,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifact_root', required=True)
    parser.add_argument('--circuit', required=True)
    parser.add_argument('--config', action='append', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = archive_shared_synthesis_mismatches(
        args.artifact_root,
        args.circuit,
        args.config,
        args.output,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
