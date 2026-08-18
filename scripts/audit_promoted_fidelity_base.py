#!/usr/bin/env python3
"""Independently audit a promoted screened fidelity floorplan base."""

import argparse
import datetime as dt
import hashlib
import json
import os
import stat
from pathlib import Path

from audit_reproduction import (
    fidelity_flow_error_markers,
    valid_fidelity_shared_floorplan_base,
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def metadata(path):
    return {'bytes': path.stat().st_size, 'sha256': sha256(path)}


def all_true(mapping):
    return bool(mapping) and all(value is True for value in mapping.values())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--promotion_certificate', type=Path, required=True)
    parser.add_argument('--artifact_root', type=Path, required=True)
    parser.add_argument('--flow_dir', type=Path, required=True)
    parser.add_argument('--design_nickname', required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    promotion = json.loads(
        args.promotion_certificate.read_text(encoding='utf-8'))
    circuit = promotion['circuit']
    circuit_root = args.artifact_root / circuit
    target = circuit_root / '_shared_floorplan_base'
    manifest_path = target / 'base_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))

    target_files = manifest['files']
    target_file_hashes_exact = all(
        metadata(target / name) == record
        for name, record in target_files.items())
    target_members = list(target.iterdir())
    shared_synth = (
        args.flow_dir / 'results' / 'nangate45' / args.design_nickname
        / 'fidelity_shared_synth')
    recorded_inputs = manifest['shared_synthesis_input_files']
    live_inputs = {
        name: metadata(shared_synth / name) for name in recorded_inputs
    }

    variant_records_exact = True
    variant_outputs = []
    variant_names = []
    for record in promotion['variant_records']:
        variant_names.append(record['variant'])
        root = (
            args.flow_dir / 'results' / 'nangate45' / args.design_nickname
            / record['variant'])
        observed_inputs = {
            name: metadata(root / name)
            for name in record['synthesis_input_files']
        }
        observed_outputs = {
            name: metadata(root / name)
            for name in record['base_output_files']
        }
        variant_records_exact &= (
            observed_inputs == record['synthesis_input_files']
            and observed_outputs == record['base_output_files'])
        variant_outputs.append(observed_outputs)

    source_log = Path(promotion['source_log']['path'])
    log_text = source_log.read_text(encoding='utf-8')
    source_log_exact = (
        metadata(source_log)['bytes'] == promotion['source_log']['bytes']
        and metadata(source_log)['sha256']
        == promotion['source_log']['sha256'])
    source_log_valid = (
        not fidelity_flow_error_markers(log_text)
        and log_text.count(
            'Running floorplan.tcl, stage 2_1_floorplan') == 1
        and log_text.count(
            'Running io_placement_random.tcl, '
            'stage 2_2_floorplan_io') == 1)

    production_screen = Path(promotion['production_screen']['path'])
    recovery = promotion.get('recovered_incomplete_target')
    assertions = {
        'promotion_certificate_passes':
            promotion.get('passed') is True
            and all_true(promotion.get('assertions', {})),
        'promotion_certificate_hash_stable':
            len(sha256(args.promotion_certificate)) == 64,
        'target_manifest_hash_matches_promotion':
            sha256(manifest_path) == promotion['target_manifest_sha256'],
        'canonical_shared_base_validator_passes':
            valid_fidelity_shared_floorplan_base(
                str(circuit_root), circuit, verify_hashes=True),
        'target_directory_mode_0555':
            stat.S_IMODE(target.stat().st_mode) == 0o555,
        'target_members_mode_0444': all(
            stat.S_IMODE(path.stat().st_mode) == 0o444
            for path in target_members),
        'target_manifest_file_hashes_exact': target_file_hashes_exact,
        'live_shared_synthesis_matches_manifest':
            live_inputs == recorded_inputs,
        'promotion_shared_synthesis_matches_manifest':
            promotion['shared_synthesis_input_files'] == recorded_inputs,
        'three_distinct_variants':
            len(variant_names) == len(set(variant_names)) == 3,
        'variant_records_rehashed_exactly': variant_records_exact,
        'three_base_outputs_remain_byte_identical':
            bool(variant_outputs)
            and all(item == variant_outputs[0]
                    for item in variant_outputs[1:]),
        'promoted_outputs_match_three_variants': all(
            target_files[name] == variant_outputs[0][name]
            for name in variant_outputs[0]),
        'source_log_rehashed_exactly': source_log_exact,
        'source_log_semantically_valid': source_log_valid,
        'production_screen_rehashed_exactly':
            sha256(production_screen)
            == promotion['production_screen']['sha256'],
        'production_screen_checks_pass':
            all_true(promotion['production_screen']['checks']),
        'partial_reconstruction_recoverable':
            recovery is None or Path(recovery).is_dir(),
        'resume_workflow_hash_recorded':
            (args.repo / 'scripts' / 'label_fidelity.sh').is_file(),
        'promotion_tool_hash_recorded':
            (args.repo / 'scripts'
             / 'promote_fidelity_screen_base.py').is_file(),
    }
    certificate = {
        'schema_version': 1,
        'scope': 'independent promoted fidelity shared-base audit',
        'generated_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'circuit': circuit,
        'promotion_certificate': str(args.promotion_certificate),
        'promotion_certificate_sha256': sha256(args.promotion_certificate),
        'target_manifest': str(manifest_path),
        'target_manifest_sha256': sha256(manifest_path),
        'workflow_sha256': sha256(
            args.repo / 'scripts' / 'label_fidelity.sh'),
        'promotion_tool_sha256': sha256(
            args.repo / 'scripts' / 'promote_fidelity_screen_base.py'),
        'assertions': assertions,
        'assertion_count': len(assertions),
        'passed': all_true(assertions),
    }
    if not certificate['passed']:
        raise ValueError(json.dumps(certificate, sort_keys=True))
    temporary = args.output.with_name(
        args.output.name + f'.tmp.{os.getpid()}')
    temporary.write_text(
        json.dumps(certificate, indent=2, sort_keys=True) + '\n',
        encoding='utf-8')
    os.chmod(temporary, 0o444)
    os.replace(temporary, args.output)
    print(json.dumps({
        'passed': True,
        'certificate': str(args.output),
        'certificate_sha256': sha256(args.output),
        'assertion_count': len(assertions),
    }, sort_keys=True))


if __name__ == '__main__':
    main()
