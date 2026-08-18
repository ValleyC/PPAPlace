#!/usr/bin/env python3
"""Atomically refresh the reproduction workflow provenance bundle."""

import argparse
import datetime
import gzip
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import tarfile
import tempfile

from audit_reproduction import PROVENANCE_WORKFLOW_PATHS


GENERATED_FILES = (
    'workflow_sha256.txt',
    'workflow_sources.tar.gz',
    'working_tree.patch',
    'reproduction_instructions.md',
    'provenance_index_sha256.txt',
)
INDEX_INPUTS = (
    'workflow_sha256.txt',
    'chipbench_flow_sha256.txt',
    'environment_sha256.txt',
    'workflow_sources.tar.gz',
)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path, data):
    directory = os.path.dirname(path)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f'.{os.path.basename(path)}.', dir=directory)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def deterministic_archive(repo_root, paths):
    output = io.BytesIO()
    with gzip.GzipFile(
            filename='', mode='wb', fileobj=output, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w') as archive:
            for relative in paths:
                absolute = os.path.join(repo_root, relative)
                with open(absolute, 'rb') as stream:
                    data = stream.read()
                info = tarfile.TarInfo(relative)
                info.size = len(data)
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ''
                info.gname = ''
                info.mode = stat.S_IMODE(os.stat(absolute).st_mode)
                archive.addfile(info, io.BytesIO(data))
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo_root', required=True)
    parser.add_argument('--reproduction_root', required=True)
    parser.add_argument('--reason', required=True)
    parser.add_argument(
        '--reproduction_doc',
        default='docs/SERVER_NATIVE_WORKFLOW.md',
        help='Publication reproduction guide, relative to --repo_root')
    args = parser.parse_args()

    repo_root = os.path.abspath(os.path.expanduser(args.repo_root))
    provenance = os.path.join(
        os.path.abspath(os.path.expanduser(args.reproduction_root)),
        'provenance')
    paths = list(PROVENANCE_WORKFLOW_PATHS)
    if len(paths) != len(set(paths)):
        raise ValueError('Duplicate workflow provenance path')
    missing = [
        relative for relative in paths
        if not os.path.isfile(os.path.join(repo_root, relative))
    ]
    if missing:
        raise FileNotFoundError(
            f'Missing workflow provenance paths: {missing}')
    for name in INDEX_INPUTS[1:3]:
        if not os.path.isfile(os.path.join(provenance, name)):
            raise FileNotFoundError(os.path.join(provenance, name))

    timestamp = datetime.datetime.now(
        datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    history = os.path.join(provenance, 'history', timestamp)
    os.makedirs(history, exist_ok=False)
    for name in GENERATED_FILES:
        source = os.path.join(provenance, name)
        if os.path.isfile(source):
            shutil.copy2(source, os.path.join(history, name))

    workflow_lines = [
        f'{sha256_file(os.path.join(repo_root, relative))}  {relative}\n'
        for relative in paths
    ]
    workflow_data = ''.join(workflow_lines).encode('utf-8')
    archive_data = deterministic_archive(repo_root, paths)
    patch_data = subprocess.run(
        ['git', 'diff', '--binary', 'HEAD', '--'],
        cwd=repo_root, check=True, stdout=subprocess.PIPE).stdout
    reproduction_doc = os.path.join(repo_root, args.reproduction_doc)
    if not os.path.isfile(reproduction_doc):
        raise FileNotFoundError(reproduction_doc)
    with open(reproduction_doc, 'rb') as stream:
        reproduction_doc_data = stream.read()

    atomic_write(
        os.path.join(provenance, 'workflow_sha256.txt'),
        workflow_data)
    atomic_write(
        os.path.join(provenance, 'workflow_sources.tar.gz'),
        archive_data)
    atomic_write(
        os.path.join(provenance, 'working_tree.patch'),
        patch_data)
    atomic_write(
        os.path.join(provenance, 'reproduction_instructions.md'),
        reproduction_doc_data)

    index_lines = [
        f'{sha256_file(os.path.join(provenance, name))}  {name}\n'
        for name in INDEX_INPUTS
    ]
    atomic_write(
        os.path.join(provenance, 'provenance_index_sha256.txt'),
        ''.join(index_lines).encode('utf-8'))
    record = {
        'generated_at_utc': datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        'reason': args.reason,
        'workflow_member_count': len(paths),
        'workflow_sha256_txt_sha256': sha256_bytes(workflow_data),
        'workflow_sources_tar_gz_sha256': sha256_bytes(archive_data),
        'working_tree_patch_sha256': sha256_bytes(patch_data),
        'provenance_index_sha256_txt_sha256': sha256_file(
            os.path.join(provenance, 'provenance_index_sha256.txt')),
    }
    atomic_write(
        os.path.join(history, 'refresh_record.json'),
        (json.dumps(record, indent=2, sort_keys=True) + '\n').encode(
            'utf-8'))
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
