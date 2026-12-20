import argparse
import json

import pytest

from scripts import seal_live_training_frontier as sealer


def install_fake_seal(monkeypatch, observed_total):
    def fake_seal(args):
        output = sealer.Path(args.output)
        output.mkdir(parents=True)
        summary = {
            'expected_total': observed_total,
            'observed_total': observed_total,
            'passed': True,
        }
        (output / 'operator_summary.json').write_text(
            json.dumps(summary) + '\n', encoding='utf-8')
        (output / 'operator_manifest.json').write_text(
            '{"passed": true}\n', encoding='utf-8')
        for path in output.iterdir():
            path.chmod(0o444)
        output.chmod(0o555)
        print(json.dumps({
            'passed': True,
            'seal': str(output),
            'total': observed_total,
        }, indent=2, sort_keys=True))

    monkeypatch.setattr(sealer, 'seal', fake_seal)


def auto_args(tmp_path, stamp='20260804T2047Z', min_total=3466):
    return argparse.Namespace(
        root=str(tmp_path / 'training'),
        output_parent=str(tmp_path / 'snapshots'),
        stamp=stamp,
        min_total=min_total,
    )


def test_seal_auto_names_from_captured_total_not_minimum(
        tmp_path, monkeypatch):
    install_fake_seal(monkeypatch, observed_total=3467)

    result = sealer.seal_auto(auto_args(tmp_path))

    output = (
        tmp_path / 'snapshots' /
        'operator_training_common_frontier_exact3467_20260804T2047Z')
    assert result['total'] == 3467
    assert result['seal'] == str(output.resolve())
    assert result['exact_name_derived_from_sealed_summary'] is True
    assert output.is_dir()
    assert not list(output.parent.glob(
        '.operator_training_common_frontier_staging_*'))


def test_seal_auto_emits_one_machine_parseable_json(
        tmp_path, monkeypatch, capsys):
    install_fake_seal(monkeypatch, observed_total=3467)

    result = sealer.seal_auto(auto_args(tmp_path))
    emitted = capsys.readouterr().out

    assert json.loads(emitted) == result
    assert emitted.count('"exact_name_derived_from_sealed_summary"') == 1


def test_seal_auto_rejects_noncanonical_stamp_before_sealing(
        tmp_path, monkeypatch):
    def unexpected_seal(_args):
        raise AssertionError('seal must not run for an invalid stamp')

    monkeypatch.setattr(sealer, 'seal', unexpected_seal)
    with pytest.raises(ValueError, match='YYYYMMDDTHHMMZ'):
        sealer.seal_auto(auto_args(tmp_path, stamp='2026-08-04'))


def test_seal_auto_retains_staging_if_exact_destination_exists(
        tmp_path, monkeypatch):
    install_fake_seal(monkeypatch, observed_total=3467)
    existing = (
        tmp_path / 'snapshots' /
        'operator_training_common_frontier_exact3467_20260804T2047Z')
    existing.mkdir(parents=True)
    marker = existing / 'existing.txt'
    marker.write_text('do not replace\n', encoding='utf-8')

    with pytest.raises(FileExistsError, match='staging seal retained'):
        sealer.seal_auto(auto_args(tmp_path))

    assert marker.read_text(encoding='utf-8') == 'do not replace\n'
    staging = list(existing.parent.glob(
        '.operator_training_common_frontier_staging_*'))
    assert len(staging) == 1
    summary = json.loads(
        (staging[0] / 'operator_summary.json').read_text(encoding='utf-8'))
    assert summary['observed_total'] == 3467
