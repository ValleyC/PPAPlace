#!/usr/bin/env python3
"""Freeze and audit an immutable prefix of an RTLMP screening sweep."""

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now():
    return dt.datetime.now(dt.timezone.utc)


def source_paths(source_dir, configs):
    return [
        source_dir / f'{config}.{suffix}'
        for config in configs
        for suffix in ('args', 'def', 'floorplan.log')
    ]


def signatures(paths):
    return {
        str(path): {
            'bytes': path.stat().st_size,
            'mtime_ns': path.stat().st_mtime_ns,
            'sha256': sha256(path),
        }
        for path in paths
    }


def wait_for_stable_sources(paths, wait_seconds, poll_seconds,
                            stability_seconds):
    deadline = time.monotonic() + wait_seconds
    while True:
        missing = [str(path) for path in paths if not path.is_file()]
        if not missing:
            first = signatures(paths)
            time.sleep(stability_seconds)
            if first == signatures(paths):
                return first
        if time.monotonic() >= deadline:
            raise TimeoutError(
                'screen prefix did not become complete and stable before '
                f'the {wait_seconds}-second deadline; missing={missing}')
        time.sleep(poll_seconds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--circuit', required=True)
    parser.add_argument('--benchmark_root', required=True)
    parser.add_argument('--source_dir', required=True)
    parser.add_argument('--snapshot_root', required=True)
    parser.add_argument('--prefix_name', required=True)
    parser.add_argument('--configs', nargs='+', required=True)
    parser.add_argument('--wait_seconds', type=int, default=0)
    parser.add_argument('--poll_seconds', type=int, default=30)
    parser.add_argument('--stability_seconds', type=int, default=5)
    args = parser.parse_args()

    source_dir = pathlib.Path(args.source_dir).resolve()
    snapshot_root = pathlib.Path(args.snapshot_root).resolve()
    configs = list(args.configs)
    if len(configs) != len(set(configs)):
        raise ValueError('configuration names must be unique')
    paths = source_paths(source_dir, configs)
    source_signatures = wait_for_stable_sources(
        paths, args.wait_seconds, args.poll_seconds, args.stability_seconds)

    stamp = utc_now().strftime('%Y%m%dT%H%M%SZ')
    snapshot_dir = snapshot_root / (
        f'operator_{args.circuit}_{args.prefix_name}_{stamp}')
    snapshot_dir.mkdir(parents=True, exist_ok=False)
    operator_passed = None
    try:
        for source in paths:
            os.link(source, snapshot_dir / source.name)

        summarizer = (
            pathlib.Path(__file__).resolve().parent /
            'summarize_rtlmp_screen.py')
        completed = subprocess.run(
            [
                sys.executable,
                str(summarizer),
                '--circuit', args.circuit,
                '--benchmark_root', str(
                    pathlib.Path(args.benchmark_root).resolve()),
                '--screen_dir', str(snapshot_dir),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        screen_manifest_path = snapshot_dir / 'screen_manifest.json'
        if not screen_manifest_path.is_file():
            raise RuntimeError(
                'screen summarizer did not publish screen_manifest.json:\n'
                + completed.stdout)
        screen = json.loads(screen_manifest_path.read_text(encoding='utf-8'))

        snapshot_files = [
            snapshot_dir / source.name for source in paths
        ]
        hardlink_checks = {
            source.name: os.path.samefile(source, snapshot_dir / source.name)
            for source in paths
        }
        mobility = screen.get('individual_macro_mobility', {})
        checks = {
            'configuration_names_exact': (
                sorted(item.get('config') for item in
                       screen.get('candidates', [])) == sorted(configs)),
            'candidate_count_exact': (
                screen.get('candidate_count') == len(configs)),
            'unique_def_identity': (
                screen.get('unique_def_count') == len(configs)),
            'unique_macro_position_identity': (
                screen.get('unique_macro_position_count') == len(configs)),
            'unique_macro_placement_identity': (
                screen.get('unique_macro_placement_count') == len(configs)),
            'no_duplicate_configurations': (
                screen.get('duplicate_configuration_count') == 0),
            'all_floorplan_logs_clean': (
                screen.get('all_floorplan_logs_clean') is True),
            'no_floorplan_error_configurations': (
                screen.get('floorplan_error_configuration_count') == 0
                and screen.get('floorplan_error_configurations') == []),
            'every_macro_exactly_mobile': (
                bool(mobility)
                and all(item.get('unique_position_count', 0) > 1
                        for item in mobility.values())),
            'every_macro_tolerance_aware_mobile': (
                bool(mobility)
                and all(item.get('tolerant_unique_position_count', 0) > 1
                        for item in mobility.values())),
            'source_snapshot_hardlinks': all(hardlink_checks.values()),
            'snapshot_hashes_equal_source': all(
                sha256(snapshot_dir / source.name)
                == source_signatures[str(source)]['sha256']
                for source in paths),
        }
        operator = {
            'generated_at_utc': utc_now().isoformat(),
            'purpose': (
                'early pairwise identity and per-macro mobility gate; '
                'the exact-20 screen remains authoritative for final '
                'fraction/span thresholds'),
            'circuit': args.circuit,
            'prefix_name': args.prefix_name,
            'configs': configs,
            'source_dir': str(source_dir),
            'snapshot_dir': str(snapshot_dir),
            'source_signatures': source_signatures,
            'source_snapshot_hardlinks': hardlink_checks,
            'screen_manifest': {
                'path': str(screen_manifest_path),
                'bytes': screen_manifest_path.stat().st_size,
                'sha256': sha256(screen_manifest_path),
                'summarizer_exit_code': completed.returncode,
                'final_exact20_style_gate_passed': screen.get('passed'),
            },
            'checks': checks,
            'passed': all(checks.values()),
        }
        manifest_path = snapshot_dir / 'operator_manifest.json'
        manifest_path.write_text(
            json.dumps(operator, indent=2, sort_keys=True) + '\n',
            encoding='utf-8')

        for path in snapshot_dir.iterdir():
            path.chmod(0o444)
        snapshot_dir.chmod(0o555)
        print(json.dumps(operator, indent=2, sort_keys=True))
        operator_passed = operator['passed']
    except BaseException:
        if snapshot_dir.exists():
            for path in snapshot_dir.iterdir():
                try:
                    path.chmod(0o644)
                except OSError:
                    pass
            try:
                snapshot_dir.chmod(0o755)
            except OSError:
                pass
        raise
    if not operator_passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
