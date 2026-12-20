#!/usr/bin/env python3
"""Atomically preserve a failed RTLMP floorplan probe with provenance."""

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import sys
import uuid
from pathlib import Path


CANDIDATE_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def require_nonempty_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f'missing or empty required file: {path}')


def archive_failed_probe(
        probe_dir, archive_dir, circuit, config, candidate, expected_args,
        failure_markers, reason):
    probe_dir = Path(probe_dir).expanduser().resolve()
    archive_dir = Path(archive_dir).expanduser().resolve()
    if CANDIDATE_RE.fullmatch(candidate) is None:
        raise ValueError(f'unsafe candidate name: {candidate!r}')
    if not failure_markers:
        raise ValueError('at least one failure marker is required')
    if archive_dir.exists():
        raise FileExistsError(f'archive already exists: {archive_dir}')

    args_path = probe_dir / f'{candidate}.args'
    log_path = probe_dir / f'{candidate}.floorplan.log'
    def_path = probe_dir / f'{candidate}.def'
    require_nonempty_file(args_path)
    require_nonempty_file(log_path)
    if def_path.exists():
        raise RuntimeError(
            f'failed probe unexpectedly published a DEF: {def_path}')

    observed_args = args_path.read_text(encoding='utf-8').split()
    if observed_args != expected_args:
        raise ValueError(
            f'argument mismatch: expected {expected_args!r}, '
            f'found {observed_args!r}')
    log_text = log_path.read_text(encoding='utf-8', errors='replace')
    missing_markers = [
        marker for marker in failure_markers if marker not in log_text]
    if missing_markers:
        raise ValueError(
            f'floorplan log lacks failure markers: {missing_markers!r}')

    archive_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_dir.parent / (
        f'.{archive_dir.name}.inprogress-{os.getpid()}-{uuid.uuid4().hex}')
    temporary.mkdir()
    files = {}
    try:
        for source in (args_path, log_path):
            destination = temporary / source.name
            os.link(source, destination)
            source_stat = source.stat()
            destination_stat = destination.stat()
            if (
                source_stat.st_dev != destination_stat.st_dev
                or source_stat.st_ino != destination_stat.st_ino
            ):
                raise RuntimeError(
                    f'hard-link verification failed: {destination}')
            destination.chmod(0o444)
            files[source.name] = {
                'source_path': str(source),
                'source_inode': source_stat.st_ino,
                'archived_inode': destination_stat.st_ino,
                'bytes': source_stat.st_size,
                'sha256': sha256(source),
            }

        checks = {
            'all_failure_markers_present': True,
            'expected_args': True,
            'no_candidate_def_published': True,
            'source_files_hard_linked': True,
        }
        manifest = {
            'schema_version': 1,
            'archived_at_utc': datetime.datetime.now(
                datetime.timezone.utc).isoformat(),
            'status': 'rejected',
            'passed': all(checks.values()),
            'circuit': circuit,
            'config': config,
            'candidate': candidate,
            'reason': reason,
            'detected_markers': failure_markers,
            'checks': checks,
            'files': files,
        }
        manifest_path = temporary / 'rejection_manifest.json'
        with manifest_path.open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        manifest_path.chmod(0o444)
        temporary.chmod(0o555)
        os.rename(temporary, archive_dir)
    except Exception:
        if temporary.exists():
            temporary.chmod(0o755)
            for path in temporary.iterdir():
                path.chmod(0o644)
            shutil.rmtree(temporary)
        raise

    return {
        'archive_dir': str(archive_dir),
        'manifest_path': str(archive_dir / 'rejection_manifest.json'),
        'manifest_sha256': sha256(
            archive_dir / 'rejection_manifest.json'),
        'checks': checks,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe_dir', required=True)
    parser.add_argument('--archive_dir', required=True)
    parser.add_argument('--circuit', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument(
        '--expected_arg', action='append', default=[], required=True)
    parser.add_argument(
        '--failure_marker', action='append', default=[], required=True)
    parser.add_argument('--reason', required=True)
    args = parser.parse_args()
    result = archive_failed_probe(
        args.probe_dir,
        args.archive_dir,
        args.circuit,
        args.config,
        args.candidate,
        args.expected_arg,
        args.failure_marker,
        args.reason,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
