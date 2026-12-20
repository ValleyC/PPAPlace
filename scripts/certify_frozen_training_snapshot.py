#!/usr/bin/env python3
"""Certify an atomically frozen training snapshot with content and tensor audits."""

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path


LABEL_RE = re.compile(r'(cfg_\d+)_final_grt\.json')
SHA256_RE = re.compile(r'[0-9a-f]{64}')
METADATA_NAMES = (
    'configs.json',
    'diversity_report.json',
    'generation_status.json',
)
ARTIFACT_INVENTORY_NAME = 'snapshot_artifacts.json'
ARTIFACT_INVENTORY_CHECKS = {
    'all_artifacts_are_regular_non_symlink_files',
    'all_artifacts_remain_hard_linked_to_sources',
    'all_artifacts_stable_while_hashed',
    'artifact_count_exact',
    'artifact_bytes_exact',
    'artifact_path_inventory_exact',
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def stable_sha256(path):
    """Hash a file and reject any metadata-visible concurrent mutation."""
    path = Path(path)
    require_file(path)
    before = path.stat()
    digest = sha256(path)
    after = path.stat()
    fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    if any(getattr(before, field) != getattr(after, field) for field in fields):
        raise RuntimeError(f'file changed while hashing: {path}')
    return digest


def load_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def label_names(circuit_dir):
    grt_dir = Path(circuit_dir) / 'grt_jsons'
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


def parse_assignments(values, field, value_parser):
    parsed = {}
    if not isinstance(values, list):
        raise ValueError(f'{field} must be a list')
    for item in values:
        if not isinstance(item, str):
            raise ValueError(f'{field} entries must be strings')
        circuit, separator, value = item.partition('=')
        if not separator or not circuit or circuit in parsed:
            raise ValueError(
                f'{field} must contain unique circuit=value entries')
        parsed[circuit] = value_parser(value)
    return parsed


def require_file(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f'missing or empty required file: {path}')
    if path.is_symlink():
        raise RuntimeError(f'required file must not be a symlink: {path}')


def snapshot_contract(pointer_path):
    pointer_path = Path(pointer_path).expanduser().resolve()
    require_file(pointer_path)
    pointer = load_json(pointer_path)
    if (
        pointer.get('passed') is not True
        or pointer.get('status')
            != 'frozen_pending_content_and_tensor_audits'
    ):
        raise ValueError('pointer is not a passing frozen snapshot pointer')

    snapshot_root = Path(pointer.get('snapshot_dir', '')).expanduser().resolve()
    if (
        not snapshot_root.is_dir()
        or snapshot_root.parent != pointer_path.parent
        or not snapshot_root.name.startswith('operator_training_frozen_exact')
    ):
        raise ValueError('pointer snapshot_dir is missing or outside audit root')
    manifest_path = snapshot_root / 'snapshot_manifest.json'
    require_file(manifest_path)
    expected_manifest_sha = pointer.get('snapshot_manifest_sha256')
    if (
        not isinstance(expected_manifest_sha, str)
        or SHA256_RE.fullmatch(expected_manifest_sha) is None
        or sha256(manifest_path) != expected_manifest_sha
    ):
        raise ValueError('snapshot manifest SHA256 does not match pointer')

    expected_counts = parse_assignments(
        pointer.get('expected_counts'), 'expected_counts', int)
    expected_signatures = parse_assignments(
        pointer.get('expected_signatures'), 'expected_signatures', str)
    if (
        not expected_counts
        or set(expected_counts) != set(expected_signatures)
        or any(count < 2 for count in expected_counts.values())
        or any(
            SHA256_RE.fullmatch(signature) is None
            for signature in expected_signatures.values()
        )
        or sum(expected_counts.values()) != pointer.get('total_pair_count')
    ):
        raise ValueError('pointer count/signature contract is invalid')

    manifest = load_json(manifest_path)
    manifest_circuits = manifest.get('circuits', {})
    if (
        manifest.get('schema_version') != 1
        or Path(manifest.get('output', '')).resolve() != snapshot_root
        or manifest.get('total_pair_count') != sum(expected_counts.values())
        or set(manifest_circuits) != set(expected_counts)
    ):
        raise ValueError('snapshot manifest top-level contract is invalid')

    hardlink_count = 0
    snapshot_bytes = 0
    initial_names = {}
    for circuit in sorted(expected_counts):
        row = manifest_circuits[circuit]
        names = label_names(snapshot_root / circuit)
        signature = filename_signature(names)
        if (
            row.get('count') != expected_counts[circuit]
            or row.get('filename_sha256') != expected_signatures[circuit]
            or len(names) != expected_counts[circuit]
            or signature != expected_signatures[circuit]
        ):
            raise ValueError(f'{circuit}: frozen filename contract mismatch')
        initial_names[circuit] = names
        for metadata_name in METADATA_NAMES:
            require_file(snapshot_root / circuit / metadata_name)
        artifacts = row.get('artifacts')
        if not isinstance(artifacts, list) or len(artifacts) != len(names):
            raise ValueError(f'{circuit}: artifact inventory mismatch')
        config_ids = set()
        for artifact in artifacts:
            config_id = artifact.get('config_id')
            if (
                not isinstance(config_id, str)
                or re.fullmatch(r'cfg_\d+', config_id) is None
                or config_id in config_ids
            ):
                raise ValueError(f'{circuit}: invalid artifact config_id')
            config_ids.add(config_id)
            destinations = {
                'def': snapshot_root / circuit / f'{config_id}_final.def',
                'label': (
                    snapshot_root / circuit / 'grt_jsons'
                    / f'{config_id}_final_grt.json'
                ),
            }
            for kind, destination in destinations.items():
                metadata = artifact.get(kind, {})
                source = Path(metadata.get('source', '')).expanduser()
                require_file(destination)
                require_file(source)
                if (
                    metadata.get('hard_link_verified') is not True
                    or destination.stat().st_size != metadata.get('size_bytes')
                    or source.stat().st_size != metadata.get('size_bytes')
                    or not os.path.samefile(source, destination)
                ):
                    raise ValueError(
                        f'{circuit}/{config_id}: {kind} hard-link mismatch')
                hardlink_count += 1
                snapshot_bytes += destination.stat().st_size

    return {
        'pointer_path': pointer_path,
        'pointer': pointer,
        'snapshot_root': snapshot_root,
        'manifest_path': manifest_path,
        'manifest': manifest,
        'expected_counts': expected_counts,
        'expected_signatures': expected_signatures,
        'initial_names': initial_names,
        'hardlink_count': hardlink_count,
        'snapshot_bytes': snapshot_bytes,
    }


def expected_artifact_inventory(contract):
    """Return the exact deterministic DEF/label inventory for a snapshot."""
    snapshot_root = contract['snapshot_root']
    records = []
    for circuit in sorted(contract['expected_counts']):
        row = contract['manifest']['circuits'][circuit]
        for artifact in sorted(
                row['artifacts'], key=lambda item: item['config_id']):
            config_id = artifact['config_id']
            destinations = {
                'def': snapshot_root / circuit / f'{config_id}_final.def',
                'label': (
                    snapshot_root / circuit / 'grt_jsons'
                    / f'{config_id}_final_grt.json'
                ),
            }
            for kind in ('def', 'label'):
                metadata = artifact[kind]
                records.append({
                    'circuit': circuit,
                    'config_id': config_id,
                    'kind': kind,
                    'relative_path': str(
                        destinations[kind].relative_to(
                            snapshot_root)).replace(os.sep, '/'),
                    'bytes': metadata['size_bytes'],
                    'source': str(
                        Path(metadata['source']).expanduser().resolve()),
                })
    return records


def artifact_aggregate_sha256(records):
    digest = hashlib.sha256()
    for record in records:
        digest.update(record['relative_path'].encode('utf-8'))
        digest.update(b'\0')
        digest.update(str(record['bytes']).encode('ascii'))
        digest.update(b'\0')
        digest.update(record['sha256'].encode('ascii'))
        digest.update(b'\n')
    return digest.hexdigest()


def build_artifact_hash_inventory(contract, output):
    """Hash every frozen DEF/label and write a deterministic audit report."""
    snapshot_root = contract['snapshot_root']
    records = []
    fingerprints = {}
    for expected in expected_artifact_inventory(contract):
        destination = snapshot_root / expected['relative_path']
        source = Path(expected['source'])
        require_file(destination)
        require_file(source)
        if (
            not os.path.samefile(source, destination)
            or destination.stat().st_size != expected['bytes']
        ):
            raise RuntimeError(
                f"artifact hard-link changed: {expected['relative_path']}")
        digest = stable_sha256(destination)
        file_stat = destination.stat()
        fingerprints[expected['relative_path']] = (
            file_stat.st_dev,
            file_stat.st_ino,
            file_stat.st_size,
            file_stat.st_mtime_ns,
            file_stat.st_ctime_ns,
        )
        records.append({
            key: expected[key]
            for key in (
                'circuit', 'config_id', 'kind', 'relative_path', 'bytes')
        } | {'sha256': digest})

    # Catch a file changed after it was hashed but before the inventory is
    # finalized. The strict completion audit later recomputes every digest.
    for expected in expected_artifact_inventory(contract):
        destination = snapshot_root / expected['relative_path']
        file_stat = destination.stat()
        fingerprint = (
            file_stat.st_dev,
            file_stat.st_ino,
            file_stat.st_size,
            file_stat.st_mtime_ns,
            file_stat.st_ctime_ns,
        )
        if fingerprint != fingerprints[expected['relative_path']]:
            raise RuntimeError(
                f"artifact changed after hashing: {expected['relative_path']}")

    checks = {
        'all_artifacts_are_regular_non_symlink_files': True,
        'all_artifacts_remain_hard_linked_to_sources': True,
        'all_artifacts_stable_while_hashed': True,
        'artifact_count_exact': (
            len(records) == contract['hardlink_count']),
        'artifact_bytes_exact': (
            sum(record['bytes'] for record in records)
            == contract['snapshot_bytes']),
        'artifact_path_inventory_exact': (
            len({record['relative_path'] for record in records})
            == len(records)),
    }
    payload = {
        'schema_version': 1,
        'generated_at_utc': datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        'passed': all(checks.values()),
        'snapshot_root': str(snapshot_root),
        'total_pair_count': sum(contract['expected_counts'].values()),
        'expected_counts': contract['expected_counts'],
        'expected_signatures': contract['expected_signatures'],
        'artifact_count': len(records),
        'artifact_bytes': sum(record['bytes'] for record in records),
        'aggregate_sha256': artifact_aggregate_sha256(records),
        'checks': checks,
        'artifacts': records,
    }
    if not payload['passed']:
        raise RuntimeError('snapshot artifact hash inventory did not pass')
    atomic_json(output, payload)
    return payload


def validate_artifact_hash_inventory(
        contract, inventory_path, verify_hashes=True):
    """Validate exact artifact paths and optionally recompute every digest."""
    inventory_path = Path(inventory_path)
    require_file(inventory_path)
    inventory = load_json(inventory_path)
    expected_records = expected_artifact_inventory(contract)
    actual_records = inventory.get('artifacts')
    if not isinstance(actual_records, list):
        raise ValueError('artifact hash inventory artifacts must be a list')
    if (
        inventory.get('schema_version') != 1
        or inventory.get('passed') is not True
        or inventory.get('snapshot_root') != str(contract['snapshot_root'])
        or inventory.get('total_pair_count')
            != sum(contract['expected_counts'].values())
        or inventory.get('expected_counts') != contract['expected_counts']
        or inventory.get('expected_signatures')
            != contract['expected_signatures']
        or inventory.get('artifact_count') != contract['hardlink_count']
        or inventory.get('artifact_bytes') != contract['snapshot_bytes']
        or set(inventory.get('checks', {})) != ARTIFACT_INVENTORY_CHECKS
        or not all(inventory.get('checks', {}).values())
        or len(actual_records) != len(expected_records)
    ):
        raise ValueError('artifact hash inventory top-level contract invalid')

    normalized = []
    for expected, actual in zip(expected_records, actual_records):
        identity_fields = (
            'circuit', 'config_id', 'kind', 'relative_path', 'bytes')
        if any(actual.get(field) != expected[field]
               for field in identity_fields):
            raise ValueError('artifact hash inventory path contract invalid')
        digest = actual.get('sha256')
        if (
            not isinstance(digest, str)
            or SHA256_RE.fullmatch(digest) is None
        ):
            raise ValueError('artifact hash inventory SHA256 invalid')
        normalized.append({
            field: actual[field] for field in identity_fields
        } | {'sha256': digest})
        if verify_hashes:
            destination = (
                contract['snapshot_root'] / actual['relative_path'])
            if stable_sha256(destination) != digest:
                raise ValueError(
                    f"artifact content hash mismatch: "
                    f"{actual['relative_path']}")

    aggregate = artifact_aggregate_sha256(normalized)
    if aggregate != inventory.get('aggregate_sha256'):
        raise ValueError('artifact aggregate SHA256 mismatch')
    return {
        'artifact_count': len(normalized),
        'artifact_bytes': sum(record['bytes'] for record in normalized),
        'aggregate_sha256': aggregate,
        'hashes_recomputed': bool(verify_hashes),
    }


def run_audit(command, log_path):
    with Path(log_path).open('x', encoding='utf-8') as log:
        log.write('command=' + json.dumps(command) + '\n')
        log.flush()
        completed = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
        log.write(f'exit_code={completed.returncode}\n')
        log.flush()
        os.fsync(log.fileno())
    if completed.returncode:
        raise RuntimeError(
            f'audit exited {completed.returncode}: {command[1]}')


def validate_reports(contract, content_reports, tensor_report):
    expected_counts = contract['expected_counts']
    expected_signatures = contract['expected_signatures']
    for circuit, path in content_reports.items():
        report = load_json(path)
        snapshot = {
            'count': expected_counts[circuit],
            'filename_sha256': expected_signatures[circuit],
        }
        if (
            report.get('passed') is not True
            or report.get('start_snapshot') != snapshot
            or report.get('end_snapshot') != snapshot
            or report.get('label_pair_count') != expected_counts[circuit]
            or report.get('errors') != []
            or not all(report.get('checks', {}).values())
        ):
            raise ValueError(f'{circuit}: content audit did not pass exactly')

    tensor = load_json(tensor_report)
    if (
        tensor.get('passed') is not True
        or tensor.get('started_counts') != expected_counts
        or tensor.get('ended_counts') != expected_counts
        or tensor.get('started_signatures') != expected_signatures
        or tensor.get('expected_counts') != expected_counts
        or tensor.get('expected_signatures') != expected_signatures
        or tensor.get('snapshot_stable') is not True
        or set(tensor.get('circuits', {})) != set(expected_counts)
        or not all(tensor.get('checks', {}).values())
    ):
        raise ValueError('combined tensor audit did not pass exactly')
    for circuit, count in expected_counts.items():
        row = tensor['circuits'][circuit]
        if (
            row.get('passed') is not True
            or row.get('sample_count') != count
            or row.get('unique_tensor_hash_count') != count
            or row.get('forward_shape') != [2, 4]
            or row.get('errors') != []
            or not all(row.get('checks', {}).values())
        ):
            raise ValueError(
                f'{circuit}: production tensor checks did not all pass')


def seal_tree(root):
    root = Path(root)
    for path in root.rglob('*'):
        if path.is_symlink():
            raise RuntimeError(f'certificate tree contains symlink: {path}')
        if path.is_file():
            path.chmod(0o444)
    for path in sorted(
            (path for path in root.rglob('*') if path.is_dir()),
            key=lambda item: len(item.parts), reverse=True):
        path.chmod(0o555)
    root.chmod(0o555)


def certify(args):
    contract = snapshot_contract(args.pointer)
    repo_root = Path(args.repo_root).expanduser().resolve()
    benchmark_root = Path(args.benchmark_root).expanduser().resolve()
    audit_python = Path(args.audit_python).expanduser().resolve()
    require_file(repo_root / 'scripts' / 'audit_live_training_labels.py')
    require_file(repo_root / 'scripts' / 'audit_live_training_tensors.py')
    if not audit_python.is_file() or not os.access(audit_python, os.X_OK):
        raise FileNotFoundError(f'audit Python is not executable: {audit_python}')
    for circuit in contract['expected_counts']:
        if not (benchmark_root / circuit).is_dir():
            raise FileNotFoundError(
                f'missing benchmark circuit: {benchmark_root / circuit}')

    output = (
        Path(args.output).expanduser().resolve()
        if args.output else
        contract['pointer_path'].parent / (
            contract['pointer_path'].stem.replace(
                '_pointer_', '_certified_'))
    )
    if output.exists():
        raise FileExistsError(f'certificate output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.parent / (
        f'.{output.name}.inprogress-{os.getpid()}-{uuid.uuid4().hex}')
    temporary.mkdir()
    (temporary / 'content').mkdir()
    (temporary / 'logs').mkdir()
    content_reports = {}
    published = False
    try:
        circuits = sorted(contract['expected_counts'])
        for circuit in circuits:
            report = temporary / 'content' / f'{circuit}.json'
            content_reports[circuit] = report
            run_audit([
                str(audit_python),
                str(repo_root / 'scripts' / 'audit_live_training_labels.py'),
                '--circuit_dir',
                str(contract['snapshot_root'] / circuit),
                '--benchmark_dir',
                str(benchmark_root / circuit),
                '--expected_count',
                str(contract['expected_counts'][circuit]),
                '--expected_signature',
                contract['expected_signatures'][circuit],
                '--output',
                str(report),
            ], temporary / 'logs' / f'content_{circuit}.log')

        tensor_report = temporary / 'tensor.json'
        tensor_command = [
            str(audit_python),
            str(repo_root / 'scripts' / 'audit_live_training_tensors.py'),
            '--root',
            str(contract['snapshot_root']),
            '--benchmark_root',
            str(benchmark_root),
            '--circuits',
            *circuits,
        ]
        for circuit in circuits:
            tensor_command.extend([
                '--expected_count',
                f"{circuit}={contract['expected_counts'][circuit]}",
                '--expected_signature',
                f"{circuit}={contract['expected_signatures'][circuit]}",
            ])
        tensor_command.extend(['--output', str(tensor_report)])
        run_audit(
            tensor_command, temporary / 'logs' / 'tensor.log')
        validate_reports(contract, content_reports, tensor_report)

        final_names = {
            circuit: label_names(contract['snapshot_root'] / circuit)
            for circuit in circuits
        }
        if final_names != contract['initial_names']:
            raise RuntimeError('frozen snapshot filename set changed during audits')

        artifact_inventory_path = temporary / ARTIFACT_INVENTORY_NAME
        artifact_inventory = build_artifact_hash_inventory(
            contract, artifact_inventory_path)
        validate_artifact_hash_inventory(
            contract, artifact_inventory_path, verify_hashes=False)

        report_paths = {
            f'content/{circuit}.json': path
            for circuit, path in content_reports.items()
        }
        report_paths['tensor.json'] = tensor_report
        report_paths[ARTIFACT_INVENTORY_NAME] = artifact_inventory_path
        for path in sorted((temporary / 'logs').iterdir()):
            report_paths[f'logs/{path.name}'] = path
        reports = {
            name: {
                'bytes': path.stat().st_size,
                'sha256': sha256(path),
            }
            for name, path in sorted(report_paths.items())
        }
        checks = {
            'pointer_contract_valid': True,
            'snapshot_manifest_hash_valid': True,
            'snapshot_circuit_contract_valid': True,
            'snapshot_artifact_hardlinks_valid': True,
            'content_reports_exact_and_passed': True,
            'combined_tensor_report_exact_and_passed': True,
            'all_production_tensor_checks_passed': True,
            'snapshot_filename_sets_stable_during_audits': True,
            'snapshot_artifact_content_hashes_recorded': True,
            'report_hashes_recorded': bool(reports),
        }
        certificate = {
            'schema_version': 2,
            'created_at_utc': datetime.datetime.now(
                datetime.timezone.utc).isoformat(),
            'passed': all(checks.values()),
            'status': 'frozen_content_and_tensor_certified',
            'pointer_path': str(contract['pointer_path']),
            'pointer_sha256': sha256(contract['pointer_path']),
            'snapshot_root': str(contract['snapshot_root']),
            'snapshot_manifest_sha256': sha256(contract['manifest_path']),
            'total_pair_count': sum(contract['expected_counts'].values()),
            'expected_counts': contract['expected_counts'],
            'expected_signatures': contract['expected_signatures'],
            'hard_linked_artifact_count': contract['hardlink_count'],
            'hard_linked_artifact_bytes': contract['snapshot_bytes'],
            'artifact_inventory_sha256': sha256(artifact_inventory_path),
            'snapshot_artifact_content_sha256':
                artifact_inventory['aggregate_sha256'],
            'checks': checks,
            'reports': reports,
        }
        atomic_json(temporary / 'certificate.json', certificate)
        seal_tree(temporary)
        os.rename(temporary, output)
        published = True
        directory_fd = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return {
            'output': str(output),
            'certificate': str(output / 'certificate.json'),
            'certificate_sha256': sha256(output / 'certificate.json'),
            'total_pair_count': certificate['total_pair_count'],
            'checks': checks,
            'passed': certificate['passed'],
        }
    finally:
        if temporary.exists() and not published:
            shutil.rmtree(temporary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pointer', required=True)
    parser.add_argument('--repo_root', required=True)
    parser.add_argument('--benchmark_root', required=True)
    parser.add_argument('--audit_python', default=sys.executable)
    parser.add_argument('--output')
    args = parser.parse_args()
    print(json.dumps(certify(args), indent=2, sort_keys=True))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
