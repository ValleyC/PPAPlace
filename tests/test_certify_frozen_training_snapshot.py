import json
import os

import pytest

from scripts.certify_frozen_training_snapshot import (
    build_artifact_hash_inventory,
    filename_signature,
    sha256,
    snapshot_contract,
    validate_artifact_hash_inventory,
    validate_reports,
)


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8')


def make_snapshot(tmp_path):
    audit_root = tmp_path / 'audit_snapshots'
    source = tmp_path / 'training_data' / 'demo'
    snapshot = audit_root / 'operator_training_frozen_exact2_test'
    (source / 'grt_jsons').mkdir(parents=True)
    (snapshot / 'demo' / 'grt_jsons').mkdir(parents=True)
    for metadata_name in (
        'configs.json',
        'diversity_report.json',
        'generation_status.json',
    ):
        write_json(snapshot / 'demo' / metadata_name, {'ok': True})

    artifacts = []
    names = []
    for index in (1, 2):
        config_id = f'cfg_{index:03d}'
        def_source = source / f'{config_id}_final.def'
        label_source = source / 'grt_jsons' / f'{config_id}_final_grt.json'
        def_source.write_text(
            f'VERSION 5.8 ;\n# {config_id}\n', encoding='utf-8')
        write_json(label_source, {'config_id': config_id})
        def_destination = snapshot / 'demo' / def_source.name
        label_destination = (
            snapshot / 'demo' / 'grt_jsons' / label_source.name)
        os.link(def_source, def_destination)
        os.link(label_source, label_destination)
        names.append(label_source.name)
        artifacts.append({
            'config_id': config_id,
            'def': {
                'source': str(def_source),
                'size_bytes': def_source.stat().st_size,
                'hard_link_verified': True,
            },
            'label': {
                'source': str(label_source),
                'size_bytes': label_source.stat().st_size,
                'hard_link_verified': True,
            },
        })
    signature = filename_signature(names)
    manifest = {
        'schema_version': 1,
        'output': str(snapshot),
        'total_pair_count': 2,
        'circuits': {
            'demo': {
                'count': 2,
                'filename_sha256': signature,
                'source_dir': str(source),
                'artifacts': artifacts,
            },
        },
    }
    manifest_path = snapshot / 'snapshot_manifest.json'
    write_json(manifest_path, manifest)
    pointer = audit_root / 'operator_training_test_pointer_stamp.json'
    write_json(pointer, {
        'passed': True,
        'status': 'frozen_pending_content_and_tensor_audits',
        'snapshot_dir': str(snapshot),
        'snapshot_manifest_sha256': sha256(manifest_path),
        'total_pair_count': 2,
        'expected_counts': ['demo=2'],
        'expected_signatures': [f'demo={signature}'],
    })
    return pointer, snapshot, signature


def test_snapshot_contract_and_report_validation(tmp_path):
    pointer, snapshot, signature = make_snapshot(tmp_path)
    contract = snapshot_contract(pointer)
    assert contract['expected_counts'] == {'demo': 2}
    assert contract['expected_signatures'] == {'demo': signature}
    assert contract['hardlink_count'] == 4
    assert contract['snapshot_root'] == snapshot

    content = tmp_path / 'content.json'
    exact_snapshot = {
        'count': 2,
        'filename_sha256': signature,
    }
    write_json(content, {
        'passed': True,
        'start_snapshot': exact_snapshot,
        'end_snapshot': exact_snapshot,
        'label_pair_count': 2,
        'checks': {'complete': True},
        'errors': [],
    })
    tensor = tmp_path / 'tensor.json'
    write_json(tensor, {
        'passed': True,
        'started_counts': {'demo': 2},
        'ended_counts': {'demo': 2},
        'started_signatures': {'demo': signature},
        'expected_counts': {'demo': 2},
        'expected_signatures': {'demo': signature},
        'snapshot_stable': True,
        'checks': {'complete': True},
        'circuits': {
            'demo': {
                'passed': True,
                'sample_count': 2,
                'unique_tensor_hash_count': 2,
                'forward_shape': [2, 4],
                'checks': {'complete': True},
                'errors': [],
            },
        },
    })
    validate_reports(contract, {'demo': content}, tensor)


def test_snapshot_contract_rejects_non_hardlinked_replacement(tmp_path):
    pointer, snapshot, _ = make_snapshot(tmp_path)
    target = snapshot / 'demo' / 'cfg_001_final.def'
    target.unlink()
    target.write_text('VERSION 5.8 ;\nreplacement\n', encoding='utf-8')
    with pytest.raises(ValueError, match='hard-link mismatch'):
        snapshot_contract(pointer)


def test_artifact_hash_inventory_binds_every_frozen_byte(tmp_path):
    pointer, snapshot, _ = make_snapshot(tmp_path)
    contract = snapshot_contract(pointer)
    inventory_path = tmp_path / 'snapshot_artifacts.json'

    inventory = build_artifact_hash_inventory(contract, inventory_path)
    validated = validate_artifact_hash_inventory(
        contract, inventory_path, verify_hashes=True)

    assert inventory['passed'] is True
    assert inventory['artifact_count'] == 4
    assert validated['artifact_count'] == 4
    assert validated['artifact_bytes'] == contract['snapshot_bytes']
    assert validated['hashes_recomputed'] is True
    assert (
        validated['aggregate_sha256']
        == inventory['aggregate_sha256'])


def test_artifact_hash_inventory_rejects_same_size_mutation(tmp_path):
    pointer, snapshot, _ = make_snapshot(tmp_path)
    contract = snapshot_contract(pointer)
    inventory_path = tmp_path / 'snapshot_artifacts.json'
    build_artifact_hash_inventory(contract, inventory_path)

    target = snapshot / 'demo' / 'cfg_001_final.def'
    original = target.read_bytes()
    replacement = bytearray(original)
    replacement[-2] = (
        ord('X') if replacement[-2] != ord('X') else ord('Y'))
    target.write_bytes(replacement)
    assert target.stat().st_size == len(original)

    with pytest.raises(ValueError, match='content hash mismatch'):
        validate_artifact_hash_inventory(
            contract, inventory_path, verify_hashes=True)
