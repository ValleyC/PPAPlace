#!/usr/bin/env python3
"""Losslessly archive generated DREAMPlace DEF candidates with Zstandard.

The 1,000-candidate pools are temporary inputs to post-GRT labeling. Large
ChiPBench circuits can otherwise consume hundreds of GiB before the first 500
valid pairs are selected. Each raw DEF is removed only after an atomic
compressed replacement has passed ``zstd -t``.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time


DEF_NAME = re.compile(r'cfg_(\d+)_final\.def')
ARCHIVE_NAME = re.compile(r'cfg_(\d+)_final\.def\.zst')


def config_index(path):
    name = os.path.basename(path)
    match = DEF_NAME.fullmatch(name) or ARCHIVE_NAME.fullmatch(name)
    return int(match.group(1)) if match else 10**9


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_archive(path):
    subprocess.run(
        ['zstd', '-q', '-t', path],
        check=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def decompressed_size(path):
    completed = subprocess.run(
        ['zstd', '-lv', path],
        check=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    listing = f'{completed.stdout}\n{completed.stderr}'
    match = re.search(r'Decompressed Size:.*\((\d+) B\)', listing)
    if match is None:
        raise RuntimeError(
            f'Unable to parse decompressed byte count for {path}')
    return int(match.group(1))


def archive_record(archive_path):
    validate_archive(archive_path)
    return {
        'def_file': os.path.basename(archive_path)[:-len('.zst')],
        'archive_file': os.path.basename(archive_path),
        'raw_bytes': decompressed_size(archive_path),
        'compressed_bytes': os.path.getsize(archive_path),
        'compressed_sha256': sha256(archive_path),
    }


def archive_one(raw_path):
    archive_path = raw_path + '.zst'
    raw_bytes = os.path.getsize(raw_path)
    temporary = f'{archive_path}.tmp.{os.getpid()}'
    try:
        subprocess.run(
            ['zstd', '-q', '--check', '-1', '-T1', '-f',
             '-o', temporary, raw_path],
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        validate_archive(temporary)
        os.replace(temporary, archive_path)
        os.remove(raw_path)
    finally:
        try:
            os.remove(temporary)
        except FileNotFoundError:
            pass
    return {
        'def_file': os.path.basename(raw_path),
        'archive_file': os.path.basename(archive_path),
        'raw_bytes': raw_bytes,
        'compressed_bytes': os.path.getsize(archive_path),
        'compressed_sha256': sha256(archive_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--circuit_dir', required=True)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--expected_count', type=int, default=1000)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be at least 1')

    root = os.path.abspath(os.path.expanduser(args.circuit_dir))
    output = args.output or os.path.join(
        root, 'candidate_archive_manifest.json')
    raw_files = sorted(
        (os.path.join(root, name) for name in os.listdir(root)
         if DEF_NAME.fullmatch(name)),
        key=config_index,
    )
    existing_archives = sorted(
        (os.path.join(root, name) for name in os.listdir(root)
         if re.fullmatch(r'cfg_\d+_final\.def\.zst', name)),
        key=config_index,
    )

    new_records = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(archive_one, path): path
                   for path in raw_files}
        for future in as_completed(futures):
            new_records.append(future.result())

    # An interrupted or resumed invocation can leave valid archives whose
    # records are missing from the latest manifest. Reconstruct integrity
    # metadata for every surviving frame rather than only the files archived
    # by this invocation.
    archives = sorted(
        (os.path.join(root, name) for name in os.listdir(root)
         if ARCHIVE_NAME.fullmatch(name)),
        key=config_index,
    )
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        records = list(executor.map(archive_record, archives))

    remaining_raw = sorted(
        name for name in os.listdir(root) if DEF_NAME.fullmatch(name))
    expected_names = [
        f'cfg_{index:03d}_final.def.zst'
        for index in range(args.expected_count)
    ]
    archive_names = [os.path.basename(path) for path in archives]
    manifest = {
        'circuit_dir': root,
        'completed_at': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                      time.gmtime()),
        'newly_archived_count': len(new_records),
        'preexisting_archive_count': len(existing_archives),
        'archive_count': len(archives),
        'expected_count': args.expected_count,
        'remaining_raw_count': len(remaining_raw),
        'compressed_bytes': sum(os.path.getsize(path) for path in archives),
        'records': records,
        'passed': (
            archive_names == expected_names
            and len(records) == args.expected_count
            and not remaining_raw
        ),
    }
    output_directory = os.path.dirname(os.path.abspath(output))
    with tempfile.NamedTemporaryFile(
        mode='w',
        encoding='utf-8',
        dir=output_directory,
        prefix=os.path.basename(output) + '.',
        suffix='.tmp',
        delete=False,
    ) as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = stream.name
    try:
        os.replace(temporary, output)
    finally:
        try:
            os.remove(temporary)
        except FileNotFoundError:
            pass
    print(json.dumps({key: manifest[key] for key in [
        'newly_archived_count', 'preexisting_archive_count',
        'archive_count', 'remaining_raw_count', 'compressed_bytes', 'passed',
    ]}, indent=2))
    if not manifest['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
