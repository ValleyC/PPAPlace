import json
import os
import sys

import pytest

from scripts.freeze_training_snapshot import (
    filename_signature,
    main,
)


def make_source(root):
    circuit = root / 'demo'
    (circuit / 'grt_jsons').mkdir(parents=True)
    (circuit / 'label_queue').mkdir()
    for name in (
        'configs.json',
        'diversity_report.json',
        'generation_status.json',
    ):
        (circuit / name).write_text('{}\n', encoding='utf-8')
    (circuit / 'cfg_001_final.def').write_text(
        'VERSION 5.8 ;\n', encoding='utf-8')
    (circuit / 'label_queue' / 'cfg_002_final.def').write_text(
        'VERSION 5.8 ;\n', encoding='utf-8')
    for config_id in ('cfg_001', 'cfg_002'):
        (circuit / 'grt_jsons' / f'{config_id}_final_grt.json').write_text(
            '{"ok": true}\n', encoding='utf-8')
    return circuit


def test_freeze_training_snapshot_is_exact_and_hard_linked(
        tmp_path, monkeypatch):
    root = tmp_path / 'training'
    circuit = make_source(root)
    output = tmp_path / 'snapshots' / 'exact2'
    signature = filename_signature([
        'cfg_001_final_grt.json',
        'cfg_002_final_grt.json',
    ])
    monkeypatch.setattr(sys, 'argv', [
        'freeze_training_snapshot.py',
        '--root', str(root),
        '--output', str(output),
        '--circuits', 'demo',
        '--expected_count', 'demo=2',
        '--expected_signature', f'demo={signature}',
    ])

    main()

    manifest = json.loads(
        (output / 'snapshot_manifest.json').read_text(encoding='utf-8'))
    assert manifest['total_pair_count'] == 2
    assert manifest['circuits']['demo']['filename_sha256'] == signature
    assert os.path.samefile(
        circuit / 'cfg_001_final.def',
        output / 'demo' / 'cfg_001_final.def')
    assert os.path.samefile(
        circuit / 'label_queue' / 'cfg_002_final.def',
        output / 'demo' / 'cfg_002_final.def')
    assert os.path.samefile(
        circuit / 'grt_jsons' / 'cfg_002_final_grt.json',
        output / 'demo' / 'grt_jsons' / 'cfg_002_final_grt.json')


def test_freeze_training_snapshot_rejects_wrong_count_and_cleans_temp(
        tmp_path, monkeypatch):
    root = tmp_path / 'training'
    make_source(root)
    output = tmp_path / 'snapshots' / 'wrong'
    monkeypatch.setattr(sys, 'argv', [
        'freeze_training_snapshot.py',
        '--root', str(root),
        '--output', str(output),
        '--circuits', 'demo',
        '--expected_count', 'demo=3',
    ])

    with pytest.raises(ValueError, match='expected 3 labels, found 2'):
        main()

    assert not output.exists()
    assert not list(output.parent.glob('.wrong.inprogress-*'))
