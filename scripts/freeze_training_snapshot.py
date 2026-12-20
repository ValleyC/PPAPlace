#!/usr/bin/env python3
"""Atomically freeze exact completed training DEF/post-GRT pairs."""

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


LABEL_RE = re.compile(r'(cfg_\d+)_final_grt\.json')
METADATA_NAMES = (
    'configs.json',
    'diversity_report.json',
    'generation_status.json',
)


def label_names(circuit_dir):
    grt_dir = circuit_dir / 'grt_jsons'
    if not grt_dir.is_dir():
        return []
    return sorted(
        path.name for path in grt_dir.iterdir()
        if path.is_file() and LABEL_RE.fullmatch(path.name)
    )


def filename_signature(names):
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()


def parse_assignments(parser, values, option, value_parser):
    parsed = {}
    for item in values:
        circuit, separator, value = item.partition('=')
        if (
            not separator
            or not circuit
            or circuit in parsed
        ):
            parser.error(
                f'{option} must use unique circuit=value entries: {item!r}')
        try:
            parsed[circuit] = value_parser(value)
        except (TypeError, ValueError):
            parser.error(f'invalid {option} value: {item!r}')
    return parsed


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f'missing or empty required file: {path}')


def link_file(source, destination):
    require_file(source)
    os.link(source, destination)
    source_stat = source.stat()
    destination_stat = destination.stat()
    if (
        source_stat.st_dev != destination_stat.st_dev
        or source_stat.st_ino != destination_stat.st_ino
        or source_stat.st_size != destination_stat.st_size
    ):
        raise RuntimeError(f'hard-link verification failed: {destination}')
    return {
        'source': str(source),
        'size_bytes': source_stat.st_size,
        'hard_link_verified': True,
    }


def snapshot_circuit(source_dir, destination_dir, names):
    destination_dir.mkdir()
    (destination_dir / 'grt_jsons').mkdir()
    for metadata_name in METADATA_NAMES:
        source = source_dir / metadata_name
        require_file(source)
        shutil.copy2(source, destination_dir / metadata_name)

    artifacts = []
    for label_name in names:
        match = LABEL_RE.fullmatch(label_name)
        if match is None:
            raise ValueError(f'invalid label filename: {label_name}')
        config_id = match.group(1)
        label_source = source_dir / 'grt_jsons' / label_name
        def_name = f'{config_id}_final.def'
        def_source = source_dir / def_name
        if not def_source.is_file():
            def_source = source_dir / 'label_queue' / def_name
        require_file(def_source)
        artifacts.append({
            'config_id': config_id,
            'def': link_file(def_source, destination_dir / def_name),
            'label': link_file(
                label_source,
                destination_dir / 'grt_jsons' / label_name),
        })
    return artifacts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--circuits', nargs='+', required=True)
    parser.add_argument(
        '--expected_count', action='append', default=[],
        help='Require an exact circuit=count input snapshot. May be repeated.')
    parser.add_argument(
        '--expected_signature', action='append', default=[],
        help='Require circuit=SHA256 for sorted label filenames. May be repeated.')
    args = parser.parse_args()

    circuits = list(dict.fromkeys(args.circuits))
    if len(circuits) != len(args.circuits):
        parser.error('--circuits contains duplicate names')
    expected_counts = parse_assignments(
        parser, args.expected_count, '--expected_count', int)
    expected_signatures = parse_assignments(
        parser, args.expected_signature, '--expected_signature', str)
    if expected_counts and set(expected_counts) != set(circuits):
        parser.error('--expected_count must cover exactly --circuits')
    if expected_signatures and set(expected_signatures) != set(circuits):
        parser.error('--expected_signature must cover exactly --circuits')

    root = Path(args.root).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.parent / (
        f'.{output.name}.inprogress-{os.getpid()}-{uuid.uuid4().hex}')
    temporary.mkdir()

    start = {}
    try:
        for circuit in circuits:
            source_dir = root / circuit
            names = label_names(source_dir)
            if not names:
                raise ValueError(f'no completed labels for {circuit}')
            signature = filename_signature(names)
            if (
                expected_counts
                and len(names) != expected_counts[circuit]
            ):
                raise ValueError(
                    f'{circuit}: expected {expected_counts[circuit]} labels, '
                    f'found {len(names)}')
            if (
                expected_signatures
                and signature != expected_signatures[circuit]
            ):
                raise ValueError(
                    f'{circuit}: expected signature '
                    f'{expected_signatures[circuit]}, found {signature}')
            start[circuit] = {
                'count': len(names),
                'filename_sha256': signature,
                'names': names,
            }

        manifest_circuits = {}
        for circuit in circuits:
            source_dir = root / circuit
            artifacts = snapshot_circuit(
                source_dir, temporary / circuit, start[circuit]['names'])
            end_names = label_names(source_dir)
            end_signature = filename_signature(end_names)
            if (
                end_names != start[circuit]['names']
                or end_signature != start[circuit]['filename_sha256']
            ):
                raise RuntimeError(
                    f'{circuit}: completed-label filename set changed '
                    'while freezing')
            manifest_circuits[circuit] = {
                'count': start[circuit]['count'],
                'filename_sha256': start[circuit]['filename_sha256'],
                'source_dir': str(source_dir),
                'artifacts': artifacts,
            }

        manifest = {
            'schema_version': 1,
            'created_at_utc': datetime.datetime.now(
                datetime.timezone.utc).isoformat(),
            'source_root': str(root),
            'output': str(output),
            'publication': 'atomic_directory_rename',
            'circuits': manifest_circuits,
            'total_pair_count': sum(
                row['count'] for row in manifest_circuits.values()),
        }
        manifest_path = temporary / 'snapshot_manifest.json'
        with manifest_path.open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(temporary, output)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise

    print(json.dumps({
        'output': str(output),
        'total_pair_count': manifest['total_pair_count'],
        'circuits': {
            circuit: {
                'count': row['count'],
                'filename_sha256': row['filename_sha256'],
            }
            for circuit, row in manifest_circuits.items()
        },
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
