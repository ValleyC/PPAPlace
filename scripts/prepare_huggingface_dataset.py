#!/usr/bin/env python3
"""Build a verified, manually uploadable PPAPlace training-data release.

The release contains only the 5,000 selected DEF/post-GRT label pairs from a
certified frozen snapshot.  It intentionally excludes candidate pools,
operator logs, absolute server paths, and failed/intermediate flow products.
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path


CIRCUITS = (
    'bp_be12',
    'bp_fe',
    'bp_multi',
    'dft68',
    'ethernet',
    'isa_npu',
    'mor1kx',
    'or1200',
    'swerv_wrapper43',
    'vga_lcd',
)
PAIR_COUNT = 500
LABEL_KEYS = {
    'wns': 'globalroute__timing__setup__ws',
    'tns': 'globalroute__timing__setup__tns',
    'power': 'globalroute__power__total',
    'area': 'globalroute__design__core__area',
}
HYPERPARAMETER_KEYS = (
    'density_weight',
    'learning_rate',
    'gamma',
    'target_density',
    'stop_overflow',
    'random_seed',
    'gp_noise_ratio',
    'wirelength',
    'macro_halo_x',
    'macro_halo_y',
    'iteration',
)


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path, block_size=4 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(block_size), b''):
            digest.update(block)
    return digest.hexdigest()


def load_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def atomic_json(path, payload):
    temporary = Path(str(path) + '.tmp')
    with open(temporary, 'w', encoding='utf-8', newline='\n') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write('\n')
    os.replace(temporary, path)


def atomic_text(path, text):
    temporary = Path(str(path) + '.tmp')
    with open(temporary, 'w', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    os.replace(temporary, path)


def copy_metadata(source, destination):
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(destination) + '.tmp')
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def wait_for_pid(pid, poll_seconds, log):
    if not pid:
        return
    proc_path = Path('/proc') / str(pid)
    while proc_path.exists():
        log(f'Waiting for existing strict-audit PID {pid} before compression.')
        time.sleep(poll_seconds)


def validate_sources(snapshot, certificate_root):
    certificate_path = certificate_root / 'certificate.json'
    inventory_path = certificate_root / 'snapshot_artifacts.json'
    certificate = load_json(certificate_path)
    inventory = load_json(inventory_path)

    if certificate.get('passed') is not True:
        raise ValueError('Frozen certificate is not passing')
    if certificate.get('status') != 'frozen_content_and_tensor_certified':
        raise ValueError('Unexpected frozen certificate status')
    if certificate.get('total_pair_count') != len(CIRCUITS) * PAIR_COUNT:
        raise ValueError('Frozen certificate does not contain exactly 5,000 pairs')
    if certificate.get('expected_counts') != {
            circuit: PAIR_COUNT for circuit in CIRCUITS}:
        raise ValueError('Frozen certificate circuit counts differ from 10 x 500')
    if not all(certificate.get('checks', {}).values()):
        raise ValueError('At least one frozen-certificate check is false')
    if sha256(inventory_path) != certificate.get('artifact_inventory_sha256'):
        raise ValueError('Snapshot inventory hash differs from the certificate')
    if inventory.get('passed') is not True:
        raise ValueError('Snapshot artifact inventory is not passing')
    if inventory.get('artifact_count') != len(CIRCUITS) * PAIR_COUNT * 2:
        raise ValueError('Snapshot artifact inventory is not exactly 10,000 files')
    if inventory.get('aggregate_sha256') != certificate.get(
            'snapshot_artifact_content_sha256'):
        raise ValueError('Certificate and artifact inventory aggregate differ')

    grouped = defaultdict(lambda: defaultdict(dict))
    seen_paths = set()
    for row in inventory.get('artifacts', []):
        circuit = row.get('circuit')
        config_id = row.get('config_id')
        kind = row.get('kind')
        relative = row.get('relative_path')
        if circuit not in CIRCUITS or kind not in {'def', 'label'}:
            raise ValueError(f'Unexpected inventory row: {row!r}')
        if not isinstance(config_id, str) or not config_id.startswith('cfg_'):
            raise ValueError(f'Invalid config ID: {config_id!r}')
        if relative in seen_paths:
            raise ValueError(f'Duplicate artifact path: {relative}')
        seen_paths.add(relative)
        path = snapshot / relative
        if not path.is_file() or path.stat().st_size != row.get('bytes'):
            raise ValueError(f'Missing or size-mismatched snapshot file: {relative}')
        if kind in grouped[circuit][config_id]:
            raise ValueError(f'Duplicate {kind} for {circuit}/{config_id}')
        grouped[circuit][config_id][kind] = row

    for circuit in CIRCUITS:
        if len(grouped[circuit]) != PAIR_COUNT:
            raise ValueError(f'{circuit} does not have exactly 500 configurations')
        for config_id, pair in grouped[circuit].items():
            if set(pair) != {'def', 'label'}:
                raise ValueError(f'Incomplete pair: {circuit}/{config_id}')
    return certificate, inventory, grouped


def build_sample_indexes(snapshot, grouped, output_dir):
    rows = []
    for circuit in CIRCUITS:
        configs = {
            row['config_id']: row
            for row in load_json(snapshot / circuit / 'configs.json')
        }
        for config_id in sorted(grouped[circuit]):
            pair = grouped[circuit][config_id]
            label_path = snapshot / pair['label']['relative_path']
            label = load_json(label_path)
            values = {name: label.get(key) for name, key in LABEL_KEYS.items()}
            if not all(isinstance(value, (int, float))
                       and math.isfinite(value) for value in values.values()):
                raise ValueError(f'Invalid PPA label: {circuit}/{config_id}')
            hyperparameters = configs.get(config_id)
            if hyperparameters is None:
                raise ValueError(f'Missing hyperparameters: {circuit}/{config_id}')
            row = {
                'circuit': circuit,
                'config_id': config_id,
                'archive': f'data/{circuit}.tar.zst',
                'def_member': pair['def']['relative_path'],
                'label_member': pair['label']['relative_path'],
                'def_bytes': pair['def']['bytes'],
                'label_bytes': pair['label']['bytes'],
                'def_sha256': pair['def']['sha256'],
                'label_sha256': pair['label']['sha256'],
                **values,
            }
            for key in HYPERPARAMETER_KEYS:
                row[key] = hyperparameters.get(key)
            rows.append(row)

    if len(rows) != len(CIRCUITS) * PAIR_COUNT:
        raise ValueError('Sample index does not contain exactly 5,000 rows')
    fieldnames = list(rows[0])
    csv_path = output_dir / 'samples.csv'
    jsonl_path = output_dir / 'samples.jsonl'
    csv_tmp = Path(str(csv_path) + '.tmp')
    jsonl_tmp = Path(str(jsonl_path) + '.tmp')
    with open(csv_tmp, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    with open(jsonl_tmp, 'w', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, separators=(',', ':')))
            stream.write('\n')
    os.replace(csv_tmp, csv_path)
    os.replace(jsonl_tmp, jsonl_path)
    return rows


def create_archive(snapshot, release_root, circuit, pair_rows, threads, level,
                   long_window, log):
    data_dir = release_root / 'data'
    work_dir = release_root / '.work'
    data_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / f'{circuit}.tar.zst'
    temporary = data_dir / f'.{circuit}.tar.zst.part'
    verification_path = data_dir / f'{circuit}.verified.json'
    expected = {}
    for config_id in sorted(pair_rows):
        for kind in ('def', 'label'):
            row = pair_rows[config_id][kind]
            expected[row['relative_path']] = row
    if len(expected) != PAIR_COUNT * 2:
        raise ValueError(f'{circuit} archive would not contain exactly 1,000 files')

    if archive.is_file() and verification_path.is_file():
        verification = load_json(verification_path)
        observed_hash = sha256(archive)
        if (verification.get('passed') is True
                and verification.get('archive_sha256') == observed_hash
                and verification.get('member_count') == len(expected)):
            log(f'Reusing verified archive {archive.name}.')
            return verification

    if temporary.exists():
        temporary.unlink()
    file_list = work_dir / f'{circuit}.files'
    atomic_text(file_list, ''.join(f'{name}\n' for name in sorted(expected)))
    tar_command = [
        'tar', '--create', '--format=pax', '--sort=name',
        '--mtime=UTC 1970-01-01', '--owner=0', '--group=0', '--numeric-owner',
        '--mode=u=rw,go=r', '--pax-option=delete=atime,delete=ctime',
        '--no-recursion', '-C', str(snapshot), '--files-from', str(file_list),
    ]
    zstd_command = [
        'zstd', f'-{level}', f'--long={long_window}', f'--threads={threads}',
        '--no-progress', '--force', '-o', str(temporary),
    ]
    log(f'Compressing {circuit}: {len(expected)} certified files.')
    tar_process = subprocess.Popen(tar_command, stdout=subprocess.PIPE)
    try:
        zstd_process = subprocess.run(
            zstd_command, stdin=tar_process.stdout, check=False)
    finally:
        if tar_process.stdout:
            tar_process.stdout.close()
    tar_return = tar_process.wait()
    if tar_return or zstd_process.returncode:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f'Compression failed for {circuit}: '
            f'tar={tar_return}, zstd={zstd_process.returncode}')
    os.replace(temporary, archive)

    log(f'Verifying every archived byte for {circuit}.')
    decompressor = subprocess.Popen(
        ['zstd', '--decompress', '--stdout', '--no-progress', str(archive)],
        stdout=subprocess.PIPE)
    observed = set()
    try:
        with tarfile.open(fileobj=decompressor.stdout, mode='r|') as tar_stream:
            for member in tar_stream:
                if not member.isfile():
                    raise ValueError(f'Unexpected non-file archive member: {member.name}')
                if member.name not in expected or member.name in observed:
                    raise ValueError(f'Unexpected or duplicate archive member: {member.name}')
                stream = tar_stream.extractfile(member)
                if stream is None:
                    raise ValueError(f'Cannot read archive member: {member.name}')
                digest = hashlib.sha256()
                size = 0
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                    size += len(block)
                    digest.update(block)
                reference = expected[member.name]
                if size != reference['bytes'] or digest.hexdigest() != reference['sha256']:
                    raise ValueError(f'Archived bytes differ from certificate: {member.name}')
                observed.add(member.name)
    finally:
        if decompressor.stdout:
            decompressor.stdout.close()
    if decompressor.wait() != 0:
        raise RuntimeError(f'Zstandard verification failed for {archive}')
    if observed != set(expected):
        missing = sorted(set(expected) - observed)
        raise ValueError(f'Archive is missing members: {missing[:5]}')

    verification = {
        'archive': f'data/{archive.name}',
        'archive_bytes': archive.stat().st_size,
        'archive_sha256': sha256(archive),
        'circuit': circuit,
        'def_count': PAIR_COUNT,
        'label_count': PAIR_COUNT,
        'member_count': len(expected),
        'passed': True,
        'source_bytes': sum(row['bytes'] for row in expected.values()),
        'verified_at_utc': utc_now(),
    }
    atomic_json(verification_path, verification)
    archive.chmod(0o444)
    verification_path.chmod(0o444)
    return verification


def dataset_card(manifest):
    archive_rows = '\n'.join(
        f"| `{row['circuit']}` | {row['def_count']} | {row['label_count']} | "
        f"{row['archive_bytes'] / (1024 ** 3):.2f} GiB | "
        f"`{row['archive_sha256']}` |"
        for row in manifest['archives'])
    return f"""---
pretty_name: PPAPlace Exact-5000 Training Dataset
license: other
size_categories:
- 1K<n<10K
tags:
- electronic-design-automation
- chip-placement
- physical-design
- dreamplace
- openroad
---

# PPAPlace Exact-5000 Training Dataset

This release contains the frozen training corpus used by PPAPlace: exactly
5,000 distinct mixed-size DREAMPlace placements across ten ChiPBench circuits,
with one post-global-routing OpenROAD label JSON for every DEF.

## Contents

| Circuit | DEFs | Labels | Compressed size | SHA-256 |
| --- | ---: | ---: | ---: | --- |
{archive_rows}

The uncompressed certified payload is
{manifest['source_artifact_bytes']:,} bytes. `samples.csv` and
`samples.jsonl` provide one row per pair, including archive member paths,
cryptographic hashes, PPA labels, and the DREAMPlace hyperparameters.

Each circuit archive contains only its 500 certified `*_final.def` files and
500 matching `grt_jsons/*_final_grt.json` files. Generation candidates, failed
runs, flow scratch, and machine-specific paths are intentionally excluded.

## Labels

- `wns`: `globalroute__timing__setup__ws`
- `tns`: `globalroute__timing__setup__tns`
- `power`: `globalroute__power__total`
- `area`: `globalroute__design__core__area`

## Verification

```bash
sha256sum -c SHA256SUMS
tar --use-compress-program=unzstd -xf data/bp_fe.tar.zst
```

`metadata/certificate.json` is the immutable exact-5,000 certificate.
`metadata/snapshot_artifacts.json` records the SHA-256 and byte count of every
DEF and label. Every archive was decompressed after creation and every member
was compared byte-for-byte with that inventory.

Source aggregate SHA-256:
`{manifest['source_artifact_content_sha256']}`.

## Required benchmark files

The archives contain generated placements and labels. Obtain the corresponding
ChiPBench LEF/design files separately from the upstream ChiPBench project and
follow the PPAPlace repository documentation to train or regenerate features.

## License and provenance

This upload uses `license: other` conservatively. Review
`THIRD_PARTY_NOTICES.md` and select an appropriate release license before
making the dataset public. Generated files derive from ChiPBench benchmark
designs and were produced with DREAMPlace and the ChiPBench/OpenROAD flow.
"""


def third_party_notice(chipbench_license):
    license_text = Path(chipbench_license).read_text(encoding='utf-8').rstrip()
    return f"""# Third-party notices

The PPAPlace training corpus contains generated placement DEFs and metrics
derived from ChiPBench benchmark inputs. ChiPBench's top-level license is
reproduced below. Individual benchmark designs may carry additional upstream
notices in the ChiPBench source repository. This package does not replace or
supersede those notices.

Before a public upload, the publisher should confirm the intended PPAPlace
dataset license and the redistribution terms of all constituent benchmark
designs. For that reason, the prepared Hugging Face card uses `license: other`
instead of asserting a new license grant.

## ChiPBench top-level license

```text
{license_text}
```
"""


def write_release_metadata(release_root, certificate_root, snapshot,
                           common_seal, provenance_root, chipbench_license,
                           archive_results):
    metadata = release_root / 'metadata'
    metadata.mkdir(parents=True, exist_ok=True)
    sources = {
        certificate_root / 'certificate.json': metadata / 'certificate.json',
        certificate_root / 'snapshot_artifacts.json':
            metadata / 'snapshot_artifacts.json',
        certificate_root / 'tensor.json': metadata / 'tensor_audit.json',
        snapshot / 'snapshot_manifest.json': metadata / 'snapshot_manifest.json',
        common_seal / 'operator_summary.json':
            metadata / 'exact5000_common_frontier_summary.json',
        common_seal / 'operator_manifest.json':
            metadata / 'exact5000_common_frontier_manifest.json',
        Path(str(common_seal) + '_independent_audit.json'):
            metadata / 'exact5000_independent_audit.json',
        Path(str(common_seal) + '_second_replay.json'):
            metadata / 'exact5000_second_replay.json',
        provenance_root / 'chipbench_commit.txt': metadata / 'chipbench_commit.txt',
        provenance_root / 'dreamplace_commit.txt': metadata / 'dreamplace_commit.txt',
        provenance_root / 'ppaplace_commit.txt': metadata / 'ppaplace_commit.txt',
        provenance_root / 'toolchain_and_hardware.txt':
            metadata / 'toolchain_and_hardware.txt',
        provenance_root / 'workflow_sha256.txt': metadata / 'workflow_sha256.txt',
        provenance_root / 'workflow_sources.tar.gz':
            metadata / 'workflow_sources.tar.gz',
        provenance_root / 'working_tree.patch': metadata / 'working_tree.patch',
    }
    for source, destination in sources.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        copy_metadata(source, destination)

    certificate = load_json(certificate_root / 'certificate.json')
    manifest = {
        'archives': sorted(archive_results, key=lambda row: row['circuit']),
        'created_at_utc': utc_now(),
        'dataset_name': 'PPAPlace Exact-5000 Training Dataset',
        'expected_circuits': list(CIRCUITS),
        'pairs_per_circuit': PAIR_COUNT,
        'passed': all(row.get('passed') is True for row in archive_results),
        'schema_version': 1,
        'source_artifact_bytes': certificate['hard_linked_artifact_bytes'],
        'source_artifact_content_sha256':
            certificate['snapshot_artifact_content_sha256'],
        'source_artifact_count': certificate['hard_linked_artifact_count'],
        'source_certificate_sha256': sha256(certificate_root / 'certificate.json'),
        'total_pairs': len(CIRCUITS) * PAIR_COUNT,
    }
    if not manifest['passed'] or len(archive_results) != len(CIRCUITS):
        raise ValueError('Not all ten circuit archives passed')
    atomic_json(release_root / 'release_manifest.json', manifest)
    atomic_text(release_root / 'README.md', dataset_card(manifest))
    atomic_text(
        release_root / 'THIRD_PARTY_NOTICES.md',
        third_party_notice(chipbench_license))
    return manifest


def write_checksums(release_root):
    excluded_parts = {'.work'}
    excluded_names = {'SHA256SUMS', 'PREPARATION_IN_PROGRESS'}
    files = []
    for path in release_root.rglob('*'):
        relative = path.relative_to(release_root)
        if (path.is_file() and path.name not in excluded_names
                and not any(part in excluded_parts for part in relative.parts)):
            files.append((relative.as_posix(), path))
    lines = [f'{sha256(path)}  {relative}\n' for relative, path in sorted(files)]
    atomic_text(release_root / 'SHA256SUMS', ''.join(lines))
    return len(files)


def seal_release(release_root, manifest, checksum_count):
    shutil.rmtree(release_root / '.work', ignore_errors=True)
    marker = release_root / 'PREPARATION_IN_PROGRESS'
    marker.unlink(missing_ok=True)
    ready = {
        'archive_count': len(CIRCUITS),
        'checksum_entry_count': checksum_count,
        'dataset_total_pairs': len(CIRCUITS) * PAIR_COUNT,
        'passed': True,
        'prepared_at_utc': utc_now(),
        'release_manifest_sha256': sha256(release_root / 'release_manifest.json'),
        'source_artifact_content_sha256':
            manifest['source_artifact_content_sha256'],
    }
    atomic_json(release_root / 'READY_TO_UPLOAD.json', ready)
    # Include the readiness marker in a final checksum rewrite.
    checksum_count = write_checksums(release_root)
    ready['checksum_entry_count'] = checksum_count
    atomic_json(release_root / 'READY_TO_UPLOAD.json', ready)
    write_checksums(release_root)
    for path in release_root.rglob('*'):
        if path.is_file():
            path.chmod(0o444)
    for path in sorted(
            (item for item in release_root.rglob('*') if item.is_dir()),
            key=lambda item: len(item.parts), reverse=True):
        path.chmod(0o555)
    release_root.chmod(0o555)
    return ready


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--certificate_root', type=Path, required=True)
    parser.add_argument('--common_seal', type=Path, required=True)
    parser.add_argument('--provenance_root', type=Path, required=True)
    parser.add_argument('--chipbench_license', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--compression_level', type=int, default=10)
    parser.add_argument('--long_window', type=int, default=27)
    parser.add_argument('--wait_pid', type=int, default=0)
    parser.add_argument('--poll_seconds', type=int, default=60)
    parser.add_argument('--validate_only', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.threads < 1 or args.threads > 8:
        raise ValueError('threads must be between 1 and 8')
    if args.poll_seconds < 10:
        raise ValueError('poll_seconds must be at least 10')

    def log(message):
        print(f'{utc_now()} {message}', flush=True)

    snapshot = args.snapshot.resolve()
    certificate_root = args.certificate_root.resolve()
    release_root = args.output.resolve()
    certificate, inventory, grouped = validate_sources(
        snapshot, certificate_root)
    log(
        f"Validated {certificate['total_pair_count']} pairs and "
        f"{inventory['artifact_count']} payload files against the frozen certificate.")
    if args.validate_only:
        print(json.dumps({
            'artifact_bytes': inventory['artifact_bytes'],
            'artifact_count': inventory['artifact_count'],
            'circuits': {circuit: len(grouped[circuit]) for circuit in CIRCUITS},
            'passed': True,
            'total_pairs': certificate['total_pair_count'],
        }, indent=2, sort_keys=True))
        return

    wait_for_pid(args.wait_pid, args.poll_seconds, log)
    if release_root.exists():
        if (release_root / 'READY_TO_UPLOAD.json').is_file():
            raise FileExistsError(f'Already sealed: {release_root}')
        release_root.chmod(0o755)
    release_root.mkdir(parents=True, exist_ok=True)
    atomic_text(
        release_root / 'PREPARATION_IN_PROGRESS',
        f'{utc_now()} preparing exact-5000 upload bundle\n')
    build_sample_indexes(snapshot, grouped, release_root)

    archive_results = []
    for circuit in CIRCUITS:
        archive_results.append(create_archive(
            snapshot, release_root, circuit, grouped[circuit], args.threads,
            args.compression_level, args.long_window, log))
    manifest = write_release_metadata(
        release_root, certificate_root, snapshot, args.common_seal.resolve(),
        args.provenance_root.resolve(), args.chipbench_license.resolve(),
        archive_results)
    checksum_count = write_checksums(release_root)
    ready = seal_release(release_root, manifest, checksum_count)
    log(f'Upload bundle is complete: {release_root}')
    print(json.dumps(ready, indent=2, sort_keys=True))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        raise
