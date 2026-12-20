#!/usr/bin/env python3
"""Seal and independently audit a stable live training-data frontier.

The live training corpus is append-only while OpenROAD labelers continue to
run.  This utility snapshots the already-published per-circuit content and
production-tensor audit reports without pausing producers.  Publication is
atomic and every sealed member is read-only and hash-bound by a manifest.

The ``audit`` subcommand is intentionally a separate process entry point.  It
revalidates the immutable seal and reparses every corresponding source label
instead of trusting the summary written by ``seal``.
"""

import argparse
import contextlib
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import stat
import sys
import uuid
from pathlib import Path


CIRCUITS = (
    'bp_fe',
    'bp_be12',
    'isa_npu',
    'bp_multi',
    'or1200',
    'swerv_wrapper43',
    'vga_lcd',
    'ethernet',
    'dft68',
    'mor1kx',
)
PPA_FIELDS = ('WNS', 'TNS', 'Power', 'Area')
LABEL_KEYS = {
    'WNS': 'globalroute__timing__setup__ws',
    'TNS': 'globalroute__timing__setup__tns',
    'Power': 'globalroute__power__total',
    'Area': 'globalroute__design__core__area',
}
CONFIG_RE = re.compile(r'cfg_\d+')
SHA256_RE = re.compile(r'[0-9a-f]{64}')
STAMP_RE = re.compile(r'\d{8}T\d{4}Z')


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(path):
    row = Path(path).stat()
    return (
        row.st_dev,
        row.st_ino,
        row.st_size,
        row.st_mtime_ns,
        row.st_ctime_ns,
    )


def require_regular_file(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f'missing, empty, or non-regular file: {path}')


def stable_read_bytes(path):
    path = Path(path)
    require_regular_file(path)
    before = fingerprint(path)
    payload = path.read_bytes()
    after = fingerprint(path)
    if before != after or len(payload) != before[2]:
        raise RuntimeError(f'file changed while being read: {path}')
    return payload


def stable_read_json(path):
    return json.loads(stable_read_bytes(path))


def stable_copy(source, destination):
    source = Path(source)
    destination = Path(destination)
    payload = stable_read_bytes(source)
    with destination.open('xb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    if stable_read_bytes(source) != payload:
        raise RuntimeError(f'source changed after stable copy: {source}')
    if stable_read_bytes(destination) != payload:
        raise RuntimeError(f'copy verification failed: {destination}')
    return sha256_bytes(payload)


def atomic_json(path, payload, mode=None):
    path = Path(path)
    temporary = path.with_name(
        f'.{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    if mode is not None:
        temporary.chmod(mode)
    os.replace(temporary, path)


def fsync_directory(path):
    """Persist a directory rename where the platform exposes directory FDs."""
    try:
        directory_fd = os.open(path, os.O_RDONLY)
    except PermissionError:
        if os.name == 'nt':
            return
        raise
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def filename_signature(names):
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()


def ppa_row(row):
    return {field: row[field] for field in PPA_FIELDS}


def ppa_inventory(rows):
    inventory = {}
    for row in rows:
        config_id = row.get('config_id')
        if (
            not isinstance(config_id, str)
            or CONFIG_RE.fullmatch(config_id) is None
            or config_id in inventory
        ):
            raise ValueError(f'invalid or duplicate config_id: {config_id!r}')
        inventory[config_id] = ppa_row(row)
    return inventory


def all_true(value):
    return isinstance(value, dict) and bool(value) and all(
        item is True for item in value.values())


def validate_report_pair(circuit, content, tensor):
    if set(tensor.get('circuits', {})) != {circuit}:
        raise ValueError(f'{circuit}: tensor report circuit set is not exact')
    tensor_row = tensor['circuits'][circuit]
    content_snapshot = content.get('start_snapshot')
    count = content.get('label_pair_count')
    signature = (
        content_snapshot.get('filename_sha256')
        if isinstance(content_snapshot, dict) else None
    )
    expected_snapshot = {
        'count': count,
        'filename_sha256': signature,
    }
    content_inventory = ppa_inventory(content.get('pairs', []))
    tensor_inventory = ppa_inventory(tensor_row.get('samples', []))
    checks = {
        'content_passed': content.get('passed') is True,
        'content_errors_empty': content.get('errors') == [],
        'content_all_checks': all_true(content.get('checks')),
        'content_snapshot_stable': (
            content_snapshot == expected_snapshot
            and content.get('end_snapshot') == expected_snapshot
            and content.get('checks', {}).get('snapshot_stable') is True
        ),
        'content_pair_inventory': (
            isinstance(count, int)
            and count >= 2
            and len(content_inventory) == count
        ),
        'macro_mobility_direct': (
            content.get('checks', {}).get(
                'every_individual_macro_moves') is True
        ),
        'macro_mobility_tolerance_aware': (
            content.get('checks', {}).get(
                'every_individual_macro_moves_tolerance_aware') is True
        ),
        'tensor_passed': (
            tensor.get('passed') is True
            and tensor_row.get('passed') is True
        ),
        'tensor_errors_empty': tensor_row.get('errors') == [],
        'tensor_all_checks': (
            all_true(tensor.get('checks'))
            and all_true(tensor_row.get('checks'))
        ),
        'tensor_snapshot_stable': (
            tensor.get('snapshot_stable') is True
            and tensor.get('started_counts') == {circuit: count}
            and tensor.get('ended_counts') == {circuit: count}
            and tensor.get('expected_counts') == {circuit: count}
            and tensor.get('started_signatures') == {circuit: signature}
            and tensor.get('expected_signatures') == {circuit: signature}
        ),
        'tensor_sample_inventory': (
            tensor_row.get('sample_count') == count
            and len(tensor_inventory) == count
        ),
        'tensor_unique_count': (
            tensor_row.get('unique_tensor_hash_count') == count
            and tensor_row.get('checks', {}).get(
                'model_input_tensors_unique') is True
        ),
        'content_tensor_count_signature_match': (
            isinstance(count, int)
            and SHA256_RE.fullmatch(str(signature)) is not None
        ),
        'content_tensor_labels_match': (
            content_inventory == tensor_inventory
        ),
        'openroad_label_handoff_macros_fixed': (
            tensor_row.get('checks', {}).get(
                'all_macros_fixed_in_label_handoff') is True
        ),
    }
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise ValueError(f'{circuit}: report validation failed: {failed}')
    return {
        'count': count,
        'filename_sha256': signature,
        'content_inventory': content_inventory,
        'tensor_inventory': tensor_inventory,
        'label_unique_counts': content.get('label_unique_counts'),
        'unique_tensor_hash_count': tensor_row['unique_tensor_hash_count'],
        'macro_count': tensor_row.get('macro_count'),
        'checks': checks,
    }


def live_label_names(root, circuit):
    directory = Path(root) / circuit / 'grt_jsons'
    if not directory.is_dir():
        raise FileNotFoundError(f'missing label directory: {directory}')
    return sorted(
        path.name for path in directory.iterdir()
        if path.is_file() and re.fullmatch(
            r'cfg_\d+_final_grt\.json', path.name)
    )


def audited_names(inventory):
    return sorted(f'{config_id}_final_grt.json' for config_id in inventory)


def ensure_audited_source_subset(root, circuit, inventory, signature):
    names = audited_names(inventory)
    if filename_signature(names) != signature:
        raise ValueError(f'{circuit}: audited filename signature mismatch')
    live_names = live_label_names(root, circuit)
    if not set(names).issubset(live_names):
        raise ValueError(f'{circuit}: audited labels disappeared from source')
    return {
        'audited_inventory_still_present': True,
        'live_source_count_at_seal': len(live_names),
        'live_source_filename_sha256_at_seal': filename_signature(live_names),
    }


def report_pair_candidates(root, circuit):
    """Yield current and immutable historical report-pair candidates."""
    root = Path(root)
    circuit_dir = root / circuit
    yield (
        'live_current',
        circuit_dir / 'live_audit.current.json',
        circuit_dir / 'live_tensor_audit.current.json',
    )
    common_root = circuit_dir / 'common_audits'
    if common_root.is_dir():
        for directory in sorted(common_root.iterdir()):
            if directory.is_dir() and not directory.is_symlink():
                yield (
                    f'common_audit:{directory.name}',
                    directory / 'content_audit.json',
                    directory / 'tensor_audit.json',
                )
    snapshots = root / 'audit_snapshots'
    if snapshots.is_dir():
        for directory in sorted(snapshots.glob(
                'operator_training_common_frontier_exact*_*')):
            if directory.is_dir() and not directory.is_symlink():
                yield (
                    f'immutable_seal:{directory.name}',
                    directory / f'{circuit}.content_audit.json',
                    directory / f'{circuit}.tensor_audit.json',
                )


def select_report_pair(root, circuit):
    candidates = []
    errors = []
    for source_name, content_path, tensor_path in report_pair_candidates(
            root, circuit):
        try:
            content = stable_read_json(content_path)
            tensor = stable_read_json(tensor_path)
            validation = validate_report_pair(circuit, content, tensor)
            ensure_audited_source_subset(
                root,
                circuit,
                validation['content_inventory'],
                validation['filename_sha256'],
            )
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
            errors.append(f'{source_name}: {type(exc).__name__}: {exc}')
            continue
        candidates.append((
            validation['count'],
            source_name,
            content_path,
            tensor_path,
        ))
    if not candidates:
        raise ValueError(
            f'{circuit}: no valid common content/tensor report pair; '
            f'candidates={errors}')
    _, source_name, content_path, tensor_path = max(
        candidates, key=lambda row: (row[0], row[1]))
    return source_name, content_path, tensor_path


def member_metadata(path, root):
    path = Path(path)
    return {
        'path': path.relative_to(root).as_posix(),
        'size': path.stat().st_size,
        'sha256': sha256(path),
        'mode': oct(stat.S_IMODE(path.stat().st_mode)),
    }


def publish_common_pair(root, circuit, content_source, tensor_source):
    content = stable_read_json(content_source)
    tensor = stable_read_json(tensor_source)
    validation = validate_report_pair(circuit, content, tensor)
    ensure_audited_source_subset(
        root,
        circuit,
        validation['content_inventory'],
        validation['filename_sha256'],
    )
    parent = Path(root) / circuit / 'common_audits'
    output = parent / (
        f"exact{validation['count']}_{validation['filename_sha256']}")
    parent.mkdir(parents=True, exist_ok=True)
    if output.is_dir():
        existing = validate_report_pair(
            circuit,
            stable_read_json(output / 'content_audit.json'),
            stable_read_json(output / 'tensor_audit.json'),
        )
        if (
            existing['count'] != validation['count']
            or existing['filename_sha256'] != validation['filename_sha256']
        ):
            raise RuntimeError(
                f'existing common pair contract differs: {output}')
        ensure_audited_source_subset(
            root,
            circuit,
            existing['content_inventory'],
            existing['filename_sha256'],
        )
        return output, validation, False
    temporary = parent / (
        f'.{output.name}.inprogress-{os.getpid()}-{uuid.uuid4().hex}')
    temporary.mkdir()
    published = False
    try:
        content_copy = temporary / 'content_audit.json'
        tensor_copy = temporary / 'tensor_audit.json'
        stable_copy(content_source, content_copy)
        stable_copy(tensor_source, tensor_copy)
        copied_validation = validate_report_pair(
            circuit,
            stable_read_json(content_copy),
            stable_read_json(tensor_copy),
        )
        if (
            copied_validation['count'] != validation['count']
            or copied_validation['filename_sha256']
                != validation['filename_sha256']
        ):
            raise RuntimeError(f'common pair changed while copying: {circuit}')
        content_copy.chmod(0o444)
        tensor_copy.chmod(0o444)
        temporary.chmod(0o555)
        os.rename(temporary, output)
        published = True
        return output, validation, True
    finally:
        if temporary.exists() and not published:
            shutil.rmtree(temporary)


def seed_common(args):
    root = Path(args.root).expanduser().resolve()
    results = []
    for circuit in CIRCUITS:
        content_source = root / circuit / 'live_audit.current.json'
        tensor_source = root / circuit / 'live_tensor_audit.current.json'
        try:
            output, validation, created = publish_common_pair(
                root, circuit, content_source, tensor_source)
        except (
                KeyError, TypeError, ValueError, RuntimeError, OSError,
                json.JSONDecodeError) as exc:
            results.append({
                'circuit': circuit,
                'published': False,
                'reason': f'{type(exc).__name__}: {exc}',
            })
            continue
        results.append({
            'circuit': circuit,
            'published': True,
            'created': created,
            'count': validation['count'],
            'filename_sha256': validation['filename_sha256'],
            'output': str(output),
        })
    print(json.dumps({
        'passed': True,
        'results': results,
        'published_circuit_count': sum(
            row['published'] for row in results),
    }, indent=2, sort_keys=True))


def seal(args):
    root = Path(args.root).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.parent / (
        f'.{output.name}.inprogress-{os.getpid()}-{uuid.uuid4().hex}')
    temporary.mkdir()
    published = False
    try:
        rows = []
        for circuit in CIRCUITS:
            source_name, content_source, tensor_source = select_report_pair(
                root, circuit)
            content_copy = temporary / f'{circuit}.content_audit.json'
            tensor_copy = temporary / f'{circuit}.tensor_audit.json'
            content_sha = stable_copy(content_source, content_copy)
            tensor_sha = stable_copy(tensor_source, tensor_copy)
            content = stable_read_json(content_copy)
            tensor = stable_read_json(tensor_copy)
            validation = validate_report_pair(circuit, content, tensor)
            source_state = ensure_audited_source_subset(
                root,
                circuit,
                validation['content_inventory'],
                validation['filename_sha256'],
            )
            checks = dict(validation['checks'])
            checks.pop('openroad_label_handoff_macros_fixed')
            checks['audited_inventory_still_present_in_append_only_source'] = (
                source_state['audited_inventory_still_present']
            )
            rows.append({
                'circuit': circuit,
                'count': validation['count'],
                'filename_sha256': validation['filename_sha256'],
                'content_audit_sha256': content_sha,
                'tensor_audit_sha256': tensor_sha,
                'label_unique_counts': validation['label_unique_counts'],
                'unique_tensor_hash_count': (
                    validation['unique_tensor_hash_count']),
                'audited_inventory_still_present': True,
                'live_source_count_at_seal': (
                    source_state['live_source_count_at_seal']),
                'live_source_filename_sha256_at_seal': (
                    source_state['live_source_filename_sha256_at_seal']),
                'report_pair_source': source_name,
                'assertions': checks,
            })

        observed_total = sum(row['count'] for row in rows)
        if observed_total < args.min_total:
            raise ValueError(
                f'common frontier {observed_total} is below '
                f'--min_total {args.min_total}')
        requirements = {
            'ten_manuscript_training_circuits': (
                tuple(row['circuit'] for row in rows) == CIRCUITS),
            'all_content_audits_pass': all(
                row['assertions']['content_passed'] for row in rows),
            'all_tensor_audits_pass': all(
                row['assertions']['tensor_passed'] for row in rows),
            'source_filename_snapshots_stable_during_each_audit': all(
                row['assertions']['content_snapshot_stable']
                and row['assertions']['tensor_snapshot_stable']
                for row in rows),
            'audited_inventories_still_present_in_append_only_sources': all(
                row['audited_inventory_still_present'] for row in rows),
            'all_macros_move_across_samples': all(
                row['assertions']['macro_mobility_direct'] for row in rows),
            'all_macros_move_tolerance_aware_across_samples': all(
                row['assertions']['macro_mobility_tolerance_aware']
                for row in rows),
            'all_model_input_tensors_unique_within_circuit': all(
                row['assertions']['tensor_unique_count'] for row in rows),
            'content_tensor_labels_identical': all(
                row['assertions']['content_tensor_labels_match']
                for row in rows),
            'ppa_vectors_not_collapsed': all(
                any(value > 1 for key, value in row['label_unique_counts'].items()
                    if key != 'Area')
                for row in rows),
        }
        if not all(requirements.values()):
            failed = sorted(
                name for name, passed in requirements.items() if not passed)
            raise ValueError(f'summary requirements failed: {failed}')
        summary = {
            'schema_version': 1,
            'generated_at_utc': utc_now(),
            'scope': (
                'immutable common content+production-tensor audit frontier; '
                'live sources are append-only and may already be ahead'),
            'expected_total': observed_total,
            'observed_total': observed_total,
            'passed': True,
            'requirements': requirements,
            'circuits': rows,
        }
        summary_path = temporary / 'operator_summary.json'
        atomic_json(summary_path, summary)
        for path in temporary.iterdir():
            if path.is_file():
                path.chmod(0o444)
        members = [
            member_metadata(path, temporary)
            for path in sorted(temporary.iterdir(), key=lambda item: item.name)
            if path.is_file()
        ]
        if len(members) != 21 or any(row['mode'] != '0o444' for row in members):
            raise RuntimeError('sealed member inventory is not exact21 mode0444')
        manifest = {
            'schema_version': 1,
            'generated_at_utc': utc_now(),
            'passed': True,
            'member_count': len(members),
            'members': members,
        }
        manifest_path = temporary / 'operator_manifest.json'
        atomic_json(manifest_path, manifest, mode=0o444)
        temporary.chmod(0o555)
        os.rename(temporary, output)
        published = True
        fsync_directory(output.parent)
        result = {
            'passed': True,
            'seal': str(output),
            'total': observed_total,
            'summary_sha256': sha256(output / 'operator_summary.json'),
            'manifest_sha256': sha256(output / 'operator_manifest.json'),
        }
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        if temporary.exists() and not published:
            shutil.rmtree(temporary)


def seal_auto(args):
    """Seal through a neutral name, then derive the exact name from it.

    A live common frontier can advance after an operator reads its count but
    before ``seal`` finishes copying all ten report pairs.  Requiring callers
    to embed that pre-read count in ``--output`` can therefore produce a
    valid seal with a misleading exact-count name.  This entry point first
    publishes an immutable staging seal, reads the count from that captured
    summary, and only then assigns the exact-count directory name.

    If the derived destination already exists, the immutable staging seal is
    deliberately retained for operator inspection instead of being deleted.
    """
    root = Path(args.root).expanduser().resolve()
    output_parent = Path(args.output_parent).expanduser().resolve()
    if STAMP_RE.fullmatch(args.stamp) is None:
        raise ValueError(
            '--stamp must use the immutable UTC form YYYYMMDDTHHMMZ')
    output_parent.mkdir(parents=True, exist_ok=True)
    staging = output_parent / (
        f'.operator_training_common_frontier_staging_{args.stamp}-'
        f'{os.getpid()}-{uuid.uuid4().hex}')
    # ``seal`` is also a CLI entry point and emits its own JSON result.  Hide
    # that internal staging report so ``seal-auto`` preserves the ordinary
    # one-command/one-JSON stdout contract for machine callers.
    with contextlib.redirect_stdout(io.StringIO()):
        seal(argparse.Namespace(
            root=str(root),
            output=str(staging),
            min_total=args.min_total,
        ))

    summary = stable_read_json(staging / 'operator_summary.json')
    observed_total = summary.get('observed_total')
    if (
        not isinstance(observed_total, int)
        or isinstance(observed_total, bool)
        or observed_total < args.min_total
        or summary.get('expected_total') != observed_total
        or summary.get('passed') is not True
    ):
        raise RuntimeError(
            f'staging seal has an invalid total contract: {staging}')
    output = output_parent / (
        f'operator_training_common_frontier_exact{observed_total}_'
        f'{args.stamp}')
    if output.exists():
        raise FileExistsError(
            f'derived output already exists; staging seal retained at '
            f'{staging}: {output}')
    os.rename(staging, output)
    fsync_directory(output_parent)
    result = {
        'passed': True,
        'seal': str(output),
        'total': observed_total,
        'summary_sha256': sha256(output / 'operator_summary.json'),
        'manifest_sha256': sha256(output / 'operator_manifest.json'),
        'exact_name_derived_from_sealed_summary': True,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def source_label(root, circuit, config_id):
    path = Path(root) / circuit / 'grt_jsons' / (
        f'{config_id}_final_grt.json')
    payload = stable_read_json(path)
    return {
        field: payload[key] for field, key in LABEL_KEYS.items()
    }


def audit(args):
    root = Path(args.root).expanduser().resolve()
    seal_root = Path(args.seal).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'output already exists: {output}')
    require_regular_file(seal_root / 'operator_manifest.json')
    require_regular_file(seal_root / 'operator_summary.json')
    manifest = stable_read_json(seal_root / 'operator_manifest.json')
    summary = stable_read_json(seal_root / 'operator_summary.json')
    summary_rows = summary.get('circuits', [])
    summary_by_circuit = {
        row.get('circuit'): row for row in summary_rows
        if isinstance(row, dict)
    }
    expected_member_names = {
        'operator_summary.json',
        *(f'{circuit}.content_audit.json' for circuit in CIRCUITS),
        *(f'{circuit}.tensor_audit.json' for circuit in CIRCUITS),
    }
    manifest_rows = manifest.get('members', [])
    manifest_by_name = {
        row.get('path'): row for row in manifest_rows
        if isinstance(row, dict)
    }
    actual_members = {
        path.name for path in seal_root.iterdir()
        if path.is_file() and path.name != 'operator_manifest.json'
    }
    manifest_hashes = all(
        name in manifest_by_name
        and sha256(seal_root / name) == manifest_by_name[name].get('sha256')
        for name in expected_member_names
    )
    manifest_sizes = all(
        name in manifest_by_name
        and (seal_root / name).stat().st_size
            == manifest_by_name[name].get('size')
        for name in expected_member_names
    )
    manifest_modes = all(
        name in manifest_by_name
        and stat.S_IMODE((seal_root / name).stat().st_mode) == 0o444
        and manifest_by_name[name].get('mode') == '0o444'
        for name in expected_member_names
    )

    content_reports_pass = True
    tensor_reports_pass = True
    labels_identical = True
    signatures_identical = True
    counts_exact = True
    all_macros_move = True
    all_tensors_unique = True
    handoff_fixed = True
    all_sources_reparsed = True
    source_labels_identical = True
    source_file_count = 0
    circuit_results = []
    for circuit in CIRCUITS:
        content = stable_read_json(
            seal_root / f'{circuit}.content_audit.json')
        tensor = stable_read_json(
            seal_root / f'{circuit}.tensor_audit.json')
        try:
            validation = validate_report_pair(circuit, content, tensor)
        except (KeyError, TypeError, ValueError):
            validation = None
        row = summary_by_circuit.get(circuit, {})
        if validation is None:
            content_reports_pass = False
            tensor_reports_pass = False
            labels_identical = False
            signatures_identical = False
            counts_exact = False
            all_macros_move = False
            all_tensors_unique = False
            handoff_fixed = False
            all_sources_reparsed = False
            source_labels_identical = False
            continue
        checks = validation['checks']
        content_reports_pass &= (
            checks['content_passed']
            and checks['content_errors_empty']
            and checks['content_all_checks'])
        tensor_reports_pass &= (
            checks['tensor_passed']
            and checks['tensor_errors_empty']
            and checks['tensor_all_checks'])
        labels_identical &= checks['content_tensor_labels_match']
        signatures_identical &= (
            checks['content_tensor_count_signature_match']
            and checks['content_snapshot_stable']
            and checks['tensor_snapshot_stable'])
        counts_exact &= (
            row.get('count') == validation['count']
            and row.get('filename_sha256') == validation['filename_sha256'])
        all_macros_move &= (
            checks['macro_mobility_direct']
            and checks['macro_mobility_tolerance_aware'])
        all_tensors_unique &= checks['tensor_unique_count']
        handoff_fixed &= checks['openroad_label_handoff_macros_fixed']
        ensure_audited_source_subset(
            root,
            circuit,
            validation['content_inventory'],
            validation['filename_sha256'],
        )
        circuit_source_identical = True
        for config_id, expected in validation['content_inventory'].items():
            try:
                observed = source_label(root, circuit, config_id)
            except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
                all_sources_reparsed = False
                circuit_source_identical = False
                continue
            source_file_count += 1
            if observed != expected:
                circuit_source_identical = False
        source_labels_identical &= circuit_source_identical
        tensor_row = tensor['circuits'][circuit]
        circuit_results.append({
            'circuit': circuit,
            'count': validation['count'],
            'source_labels_reparsed': validation['count'],
            'content_tensor_source_labels_identical': (
                circuit_source_identical),
            'unique_tensor_hash_count': (
                validation['unique_tensor_hash_count']),
            'macro_count': tensor_row.get('macro_count'),
            'all_macros_move': checks['macro_mobility_direct'],
            'all_macros_move_tolerance_aware': (
                checks['macro_mobility_tolerance_aware']),
            'fixed_openroad_handoff_verified': (
                checks['openroad_label_handoff_macros_fixed']),
        })

    observed_total = sum(row.get('count', 0) for row in summary_rows)
    assertions = {
        'ten_circuits_exact': (
            tuple(row.get('circuit') for row in summary_rows) == CIRCUITS
            and set(summary_by_circuit) == set(CIRCUITS)),
        'expected_per_circuit_counts_exact': counts_exact,
        'summary_exact_total': (
            observed_total == args.expected_total
            and summary.get('expected_total') == args.expected_total
            and summary.get('observed_total') == args.expected_total
            and summary.get('passed') is True),
        'manifest_member_count_exact21': (
            manifest.get('member_count') == 21
            and len(manifest_rows) == 21
            and set(manifest_by_name) == expected_member_names
            and actual_members == expected_member_names),
        'manifest_member_modes_0444': manifest_modes,
        'manifest_member_sha256_exact': manifest_hashes,
        'manifest_member_sizes_exact': manifest_sizes,
        'manifest_mode_0444': (
            stat.S_IMODE(
                (seal_root / 'operator_manifest.json').stat().st_mode)
            == 0o444),
        'seal_directory_mode_0555': (
            stat.S_IMODE(seal_root.stat().st_mode) == 0o555),
        'summary_sha256_manifest_bound': (
            manifest_by_name.get('operator_summary.json', {}).get('sha256')
            == sha256(seal_root / 'operator_summary.json')),
        'content_reports_pass': content_reports_pass,
        'tensor_reports_pass': tensor_reports_pass,
        'content_tensor_labels_identical': labels_identical,
        'content_tensor_signatures_identical': signatures_identical,
        'all_macros_move_across_samples': all_macros_move,
        'all_model_input_tensors_unique': all_tensors_unique,
        'openroad_label_handoff_macros_fixed': handoff_fixed,
        'all_source_labels_reparsed': (
            all_sources_reparsed
            and source_file_count == args.expected_total),
        'source_content_tensor_labels_identical': (
            source_labels_identical),
    }
    payload = {
        'schema_version': 1,
        'generated_at_utc': utc_now(),
        'scope': (
            f'independent immutable exact{args.expected_total} '
            'training frontier audit'),
        'seal': str(seal_root),
        'expected_total': args.expected_total,
        'observed_total': observed_total,
        'source_label_files_reparsed': source_file_count,
        'seal_manifest_sha256': sha256(
            seal_root / 'operator_manifest.json'),
        'seal_summary_sha256': sha256(
            seal_root / 'operator_summary.json'),
        'assertion_count': len(assertions),
        'assertions': assertions,
        'circuits': circuit_results,
        'passed': all(assertions.values()),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, payload, mode=0o444)
    print(json.dumps({
        'passed': payload['passed'],
        'output': str(output),
        'sha256': sha256(output),
        'assertion_count': len(assertions),
        'source_label_files_reparsed': source_file_count,
    }, indent=2, sort_keys=True))
    if not payload['passed']:
        raise RuntimeError('independent sealed-frontier audit did not pass')


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest='command', required=True)
    seal_parser = subparsers.add_parser('seal')
    seal_parser.add_argument('--root', required=True)
    seal_parser.add_argument('--output', required=True)
    seal_parser.add_argument('--min_total', type=int, required=True)
    seal_parser.set_defaults(func=seal)
    auto_parser = subparsers.add_parser('seal-auto')
    auto_parser.add_argument('--root', required=True)
    auto_parser.add_argument('--output-parent', required=True)
    auto_parser.add_argument('--stamp', required=True)
    auto_parser.add_argument('--min_total', type=int, required=True)
    auto_parser.set_defaults(func=seal_auto)
    seed_parser = subparsers.add_parser('seed-common')
    seed_parser.add_argument('--root', required=True)
    seed_parser.set_defaults(func=seed_common)
    audit_parser = subparsers.add_parser('audit')
    audit_parser.add_argument('--root', required=True)
    audit_parser.add_argument('--seal', required=True)
    audit_parser.add_argument('--output', required=True)
    audit_parser.add_argument('--expected_total', type=int, required=True)
    audit_parser.set_defaults(func=audit)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
