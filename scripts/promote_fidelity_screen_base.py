#!/usr/bin/env python3
"""Promote a reproducible screened 2_1/2_2 base into routed fidelity use.

This operator tool is intentionally strict.  It accepts a screen base only
when its shared-synthesis inputs match the live fidelity synthesis byte for
byte and at least two independently produced witness variants have identical
invariant floorplan outputs.  The production workflow can then resume from
the immutable, synthesis-linked base without recomputing timing repair.
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path

from audit_reproduction import fidelity_flow_error_markers


SYNTHESIS_FILES = (
    '1_synth.v',
    '1_1_yosys.v',
    '1_synth.sdc',
    '1_synth.rtlil',
    'clock_period.txt',
)
BASE_FILES = (
    '2_1_floorplan.odb',
    '2_1_floorplan.sdc',
    '2_2_floorplan_io.odb',
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def metadata(path):
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f'missing or empty file: {path}')
    return {
        'bytes': path.stat().st_size,
        'sha256': sha256(path),
    }


def file_map(root, names):
    return {name: metadata(root / name) for name in names}


def all_true(mapping):
    return bool(mapping) and all(value is True for value in mapping.values())


def atomic_json(path, value, mode=0o444):
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    os.chmod(temporary, mode)
    os.replace(temporary, path)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--circuit', required=True)
    parser.add_argument('--design_key', required=True)
    parser.add_argument('--design_nickname', required=True)
    parser.add_argument('--artifact_root', type=Path, required=True)
    parser.add_argument('--flow_dir', type=Path, required=True)
    parser.add_argument('--source_variant', required=True)
    parser.add_argument('--witness_variant', action='append', default=[])
    parser.add_argument('--source_log', type=Path, required=True)
    parser.add_argument('--source_start_epoch', type=int, required=True)
    parser.add_argument('--source_end_epoch', type=int, required=True)
    parser.add_argument('--certificate', type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if len(args.witness_variant) < 2:
        raise ValueError('at least two independent witness variants are required')
    if args.source_end_epoch < args.source_start_epoch:
        raise ValueError('source end precedes source start')

    result_root = (
        args.flow_dir / 'results' / 'nangate45' / args.design_nickname)
    shared_synth = result_root / 'fidelity_shared_synth'
    variants = [args.source_variant, *args.witness_variant]
    if len(variants) != len(set(variants)):
        raise ValueError('source and witness variants must be distinct')

    shared_inputs = file_map(shared_synth, SYNTHESIS_FILES)
    variant_records = []
    for variant in variants:
        root = result_root / variant
        inputs = file_map(root, SYNTHESIS_FILES)
        outputs = file_map(root, BASE_FILES)
        if inputs != shared_inputs:
            raise ValueError(
                f'{variant} does not use the live shared synthesis inputs')
        variant_records.append({
            'variant': variant,
            'synthesis_input_files': inputs,
            'base_output_files': outputs,
        })
    source_outputs = variant_records[0]['base_output_files']
    if any(row['base_output_files'] != source_outputs
           for row in variant_records[1:]):
        raise ValueError('independent screen bases are not byte-identical')

    log_text = args.source_log.read_text(encoding='utf-8')
    if (
        fidelity_flow_error_markers(log_text)
        or log_text.count(
            'Running floorplan.tcl, stage 2_1_floorplan') != 1
        or log_text.count(
            'Running io_placement_random.tcl, '
            'stage 2_2_floorplan_io') != 1
        or 'make: Leaving directory' not in log_text
    ):
        raise ValueError('source screen-base log is incomplete or contains errors')

    screen_manifest_path = (
        args.artifact_root.parent / 'screens'
        / f'{args.circuit}_production20' / 'screen_manifest.json')
    screen = json.loads(screen_manifest_path.read_text(encoding='utf-8'))
    screen_checks = {
        'passed': screen.get('passed') is True,
        'candidate_count_exact20': screen.get('candidate_count') == 20,
        'unique_macro_placements_exact20':
            screen.get('unique_macro_placement_count') == 20,
        'unique_macro_positions_exact20':
            screen.get('unique_macro_position_count') == 20,
        'no_fixed_macros': screen.get('fixed_coordinate_macro_count') == 0,
        'no_tolerantly_fixed_macros':
            screen.get('tolerant_fixed_coordinate_macro_count') == 0,
        'clean_floorplan_logs':
            screen.get('all_floorplan_logs_clean') is True,
        'macro_mobility':
            screen.get('individual_macro_mobility_passed') is True,
    }
    if not all_true(screen_checks):
        raise ValueError('production exact-20 screen is not valid')

    circuit_root = args.artifact_root / args.circuit
    target = circuit_root / '_shared_floorplan_base'
    recovery = None
    if target.exists():
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        recovery_root = args.artifact_root.parent / 'recoveries'
        recovery_root.mkdir(parents=True, exist_ok=True)
        recovery = recovery_root / (
            f'{args.circuit}_incomplete_shared_floorplan_base_{stamp}')
        target.rename(recovery)

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(
        prefix=f'.{args.circuit}.screen_base.tmp.', dir=target.parent))
    try:
        source_root = result_root / args.source_variant
        for name in BASE_FILES:
            shutil.copy2(source_root / name, temporary / name)
        shutil.copy2(args.source_log, temporary / 'floorplan_base.log')
        duration = args.source_end_epoch - args.source_start_epoch
        (temporary / 'stage_times.tsv').write_text(
            'stage\tstart_epoch\tend_epoch\tseconds\n'
            f'floorplan_base\t{args.source_start_epoch}\t'
            f'{args.source_end_epoch}\t{duration}\n',
            encoding='utf-8')

        files = file_map(temporary, (*BASE_FILES, 'floorplan_base.log',
                                     'stage_times.tsv'))
        manifest = {
            'status': 'success',
            'scope': 'shared_floorplan_base',
            'circuit': args.circuit,
            'design_key': args.design_key,
            'design_nickname': args.design_nickname,
            'flow_variant': 'fidelity_shared_floorplan_base',
            'captured_at': dt.datetime.now(dt.timezone.utc).isoformat(),
            'files': files,
            'shared_synthesis_input_files': shared_inputs,
            'operator_reuse_provenance': {
                'method': 'three_independent_byte_identical_screen_bases',
                'source_variant': args.source_variant,
                'witness_variants': args.witness_variant,
                'source_log': str(args.source_log),
                'source_log_sha256': sha256(args.source_log),
                'production_screen_manifest': str(screen_manifest_path),
                'production_screen_manifest_sha256':
                    sha256(screen_manifest_path),
            },
        }
        atomic_json(temporary / 'base_manifest.json', manifest)
        for path in temporary.iterdir():
            os.chmod(path, 0o444)
        os.rename(temporary, target)
        os.chmod(target, 0o555)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        if recovery is not None and not target.exists():
            recovery.rename(target)
        raise

    assertions = {
        'three_distinct_source_variants': len(variants) == 3,
        'all_synthesis_inputs_match_live_shared_synthesis': True,
        'all_base_outputs_byte_identical': True,
        'source_log_has_exact_stage_markers': True,
        'source_log_has_no_fatal_markers': True,
        'production_screen_exact20_passes': all_true(screen_checks),
        'target_directory_mode_0555':
            stat.S_IMODE(target.stat().st_mode) == 0o555,
        'target_members_mode_0444': all(
            stat.S_IMODE(path.stat().st_mode) == 0o444
            for path in target.iterdir()),
        'target_manifest_file_hashes_exact': all(
            metadata(target / name) == record
            for name, record in manifest['files'].items()),
        'target_synthesis_linkage_exact':
            manifest['shared_synthesis_input_files'] == shared_inputs,
    }
    certificate = {
        'schema_version': 1,
        'scope': 'certified screen-base promotion for routed fidelity reuse',
        'generated_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'circuit': args.circuit,
        'target': str(target),
        'target_manifest_sha256': sha256(target / 'base_manifest.json'),
        'recovered_incomplete_target': (
            str(recovery) if recovery is not None else None),
        'shared_synthesis_input_files': shared_inputs,
        'variant_records': variant_records,
        'source_log': {
            'path': str(args.source_log),
            **metadata(args.source_log),
            'start_epoch': args.source_start_epoch,
            'end_epoch': args.source_end_epoch,
            'seconds': args.source_end_epoch - args.source_start_epoch,
        },
        'production_screen': {
            'path': str(screen_manifest_path),
            'sha256': sha256(screen_manifest_path),
            'checks': screen_checks,
        },
        'assertions': assertions,
        'assertion_count': len(assertions),
        'passed': all_true(assertions),
    }
    args.certificate.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.certificate, certificate)
    print(json.dumps({
        'passed': certificate['passed'],
        'target': str(target),
        'target_manifest_sha256': certificate['target_manifest_sha256'],
        'certificate': str(args.certificate),
        'certificate_sha256': sha256(args.certificate),
        'assertion_count': len(assertions),
        'recovery': str(recovery) if recovery is not None else None,
    }, sort_keys=True))


if __name__ == '__main__':
    main()
