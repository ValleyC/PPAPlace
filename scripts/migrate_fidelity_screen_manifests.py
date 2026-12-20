#!/usr/bin/env python3
"""Rebuild legacy exact-20 screen manifests with current strict fields.

The migration is deliberately two phase.  It first hard-links all original
screen inputs into an immutable-candidate staging tree and regenerates every
manifest there.  Production manifests are replaced atomically only after all
circuits pass independent source, argument, identity, mobility, and
floorplan-log checks.
"""

import argparse
import datetime
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from scripts.audit_reproduction import (
    FIDELITY_CONFIGS,
    fidelity_config_args,
)
from scripts.summarize_rtlmp_screen import floorplan_log_error_markers


SOURCE_SUFFIXES = ('.args', '.def', '.floorplan.log')


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def atomic_copy(source, destination, mode):
    directory = os.path.dirname(destination)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f'.{os.path.basename(destination)}.', dir=directory)
    try:
        with open(source, 'rb') as input_stream, os.fdopen(
                descriptor, 'wb') as output_stream:
            shutil.copyfileobj(input_stream, output_stream)
            output_stream.flush()
            os.fsync(output_stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, destination)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_json(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True) + '\n').encode(
        'utf-8')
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
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def freeze_tree(root):
    for directory, names, files in os.walk(root, topdown=False):
        for name in files:
            os.chmod(os.path.join(directory, name), 0o444)
        for name in names:
            os.chmod(os.path.join(directory, name), 0o555)
        os.chmod(directory, 0o555)


def screen_source_files(screen_dir):
    return sorted(
        name for name in os.listdir(screen_dir)
        if name.endswith(SOURCE_SUFFIXES)
    )


def validate_staged_report(circuit, source_dir, staged_dir, report):
    candidates = report.get('candidates', [])
    rows = {
        row.get('config'): row
        for row in candidates
        if isinstance(row, dict) and isinstance(row.get('config'), str)
    }
    expected_configs = set(FIDELITY_CONFIGS)
    source_names = screen_source_files(source_dir)
    expected_names = sorted(
        f'{config}{suffix}'
        for config in FIDELITY_CONFIGS
        for suffix in SOURCE_SUFFIXES
    )
    source_metadata_match = True
    source_hardlinks = True
    logs_independently_clean = True
    candidate_hashes_match = True
    for name in expected_names:
        source = os.path.join(source_dir, name)
        staged = os.path.join(staged_dir, name)
        if not os.path.isfile(source) or not os.path.isfile(staged):
            source_metadata_match = False
            source_hardlinks = False
            continue
        source_stat = os.stat(source)
        staged_stat = os.stat(staged)
        source_metadata_match &= (
            source_stat.st_size == staged_stat.st_size
            and sha256(source) == sha256(staged)
        )
        source_hardlinks &= (
            source_stat.st_dev == staged_stat.st_dev
            and source_stat.st_ino == staged_stat.st_ino
        )
        if name.endswith('.floorplan.log'):
            with open(source, encoding='utf-8', errors='replace') as stream:
                logs_independently_clean &= not floorplan_log_error_markers(
                    stream.read())
    for config in FIDELITY_CONFIGS:
        row = rows.get(config, {})
        def_path = os.path.join(source_dir, f'{config}.def')
        log_path = os.path.join(source_dir, f'{config}.floorplan.log')
        candidate_hashes_match &= (
            row.get('def_bytes') == os.path.getsize(def_path)
            and row.get('def_sha256') == sha256(def_path)
            and row.get('floorplan_log_bytes') == os.path.getsize(log_path)
            and row.get('floorplan_log_sha256') == sha256(log_path)
            and row.get('floorplan_clean') is True
            and not row.get('floorplan_error_markers')
        )
    checks = {
        'report_passed': report.get('passed') is True,
        'candidate_count_exact_20': report.get('candidate_count') == 20,
        'configuration_names_exact': set(rows) == expected_configs,
        'configuration_arguments_exact': all(
            rows.get(config, {}).get('make_args')
            == fidelity_config_args(circuit, config)
            for config in FIDELITY_CONFIGS
        ),
        'unique_def_identity': report.get('unique_def_count') == 20,
        'unique_macro_position_identity':
            report.get('unique_macro_position_count') == 20,
        'unique_macro_placement_identity':
            report.get('unique_macro_placement_count') == 20,
        'no_duplicate_configurations':
            report.get('duplicate_configuration_count') == 0,
        'no_exact_fixed_macros':
            report.get('fixed_coordinate_macro_count') == 0,
        'no_tolerance_fixed_macros':
            report.get('tolerant_fixed_coordinate_macro_count') == 0,
        'individual_macro_mobility_passed':
            report.get('individual_macro_mobility_passed') is True,
        'all_floorplan_logs_clean':
            report.get('all_floorplan_logs_clean') is True,
        'no_floorplan_error_configurations':
            report.get('floorplan_error_configuration_count') == 0
            and report.get('floorplan_error_configurations') == [],
        'source_filename_set_exact': source_names == expected_names,
        'source_metadata_match': source_metadata_match,
        'source_snapshot_hardlinks': source_hardlinks,
        'floorplan_logs_independently_clean': logs_independently_clean,
        'candidate_hashes_match_sources': candidate_hashes_match,
    }
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reproduction_root', required=True)
    parser.add_argument('--benchmark_root', required=True)
    parser.add_argument('--migration_name', required=True)
    parser.add_argument('--circuits', nargs='+', required=True)
    args = parser.parse_args()

    reproduction_root = os.path.abspath(os.path.expanduser(
        args.reproduction_root))
    benchmark_root = os.path.abspath(os.path.expanduser(args.benchmark_root))
    screens_root = os.path.join(
        reproduction_root, 'label_fidelity', 'screens')
    migrations_root = os.path.join(
        reproduction_root, 'label_fidelity',
        'screen_manifest_migrations')
    migration_root = os.path.join(migrations_root, args.migration_name)
    os.makedirs(migrations_root, exist_ok=True)
    os.makedirs(migration_root, exist_ok=False)
    legacy_root = os.path.join(migration_root, 'legacy_manifests')
    staged_root = os.path.join(migration_root, 'staged_screens')
    os.makedirs(legacy_root)
    os.makedirs(staged_root)

    script = os.path.join(
        os.path.dirname(__file__), 'summarize_rtlmp_screen.py')
    records = {}
    all_staged_passed = True
    for circuit in args.circuits:
        source_dir = os.path.join(
            screens_root, f'{circuit}_production20')
        source_manifest = os.path.join(source_dir, 'screen_manifest.json')
        if not os.path.isfile(source_manifest):
            raise FileNotFoundError(source_manifest)
        staged_dir = os.path.join(staged_root, f'{circuit}_production20')
        os.makedirs(staged_dir)
        legacy_manifest = os.path.join(
            legacy_root, f'{circuit}_screen_manifest.json')
        shutil.copy2(source_manifest, legacy_manifest)
        source_names = screen_source_files(source_dir)
        for name in source_names:
            os.link(
                os.path.join(source_dir, name),
                os.path.join(staged_dir, name))
        log_path = os.path.join(
            migration_root, f'{circuit}_summarizer.log')
        with open(log_path, 'wb') as log:
            result = subprocess.run(
                [
                    sys.executable, script,
                    '--circuit', circuit,
                    '--benchmark_root', benchmark_root,
                    '--screen_dir', staged_dir,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        staged_manifest = os.path.join(
            staged_dir, 'screen_manifest.json')
        if not os.path.isfile(staged_manifest):
            raise RuntimeError(
                f'{circuit}: summarizer did not publish a manifest')
        report = load_json(staged_manifest)
        checks = validate_staged_report(
            circuit, source_dir, staged_dir, report)
        passed = result.returncode == 0 and all(checks.values())
        all_staged_passed &= passed
        records[circuit] = {
            'source_screen_dir': source_dir,
            'legacy_manifest_bytes': os.path.getsize(legacy_manifest),
            'legacy_manifest_sha256': sha256(legacy_manifest),
            'staged_manifest_bytes': os.path.getsize(staged_manifest),
            'staged_manifest_sha256': sha256(staged_manifest),
            'source_file_count': len(source_names),
            'summarizer_exit_code': result.returncode,
            'checks': checks,
            'staged_passed': passed,
        }

    if not all_staged_passed:
        diagnostic = {
            'status': 'staging_failed',
            'passed': False,
            'generated_at_utc': datetime.datetime.now(
                datetime.timezone.utc).isoformat(),
            'migration_name': args.migration_name,
            'circuits': records,
        }
        atomic_json(
            os.path.join(migration_root, 'operator_manifest.json'),
            diagnostic)
        raise RuntimeError('At least one staged manifest failed validation')

    for circuit in args.circuits:
        source_dir = os.path.join(
            screens_root, f'{circuit}_production20')
        destination = os.path.join(source_dir, 'screen_manifest.json')
        staged = os.path.join(
            staged_root, f'{circuit}_production20',
            'screen_manifest.json')
        mode = stat.S_IMODE(os.stat(destination).st_mode)
        atomic_copy(staged, destination, mode)
        promoted = (
            os.path.getsize(destination) == os.path.getsize(staged)
            and sha256(destination) == sha256(staged)
        )
        records[circuit]['promoted_manifest_matches_staged'] = promoted
        records[circuit]['promoted_manifest_sha256'] = sha256(destination)

    global_checks = {
        'all_staged_reports_passed': all(
            record['staged_passed'] for record in records.values()),
        'all_promoted_manifests_match_staged': all(
            record['promoted_manifest_matches_staged']
            for record in records.values()),
        'circuit_set_exact': set(records) == set(args.circuits),
        'all_legacy_manifests_preserved': all(
            os.path.isfile(os.path.join(
                legacy_root, f'{circuit}_screen_manifest.json'))
            for circuit in args.circuits),
    }
    operator = {
        'status': 'complete',
        'passed': all(global_checks.values()),
        'generated_at_utc': datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        'migration_name': args.migration_name,
        'purpose': (
            'rebuild legacy exact-20 screen manifests with independently '
            'hashed floorplan logs and fail-closed error-marker fields'),
        'circuits': records,
        'global_checks': global_checks,
    }
    operator_path = os.path.join(
        migration_root, 'operator_manifest.json')
    atomic_json(operator_path, operator)
    if not operator['passed']:
        raise RuntimeError('Manifest promotion verification failed')
    freeze_tree(migration_root)
    print(json.dumps({
        'migration_root': migration_root,
        'operator_manifest_sha256': sha256(operator_path),
        'circuits': sorted(records),
        'passed': True,
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
