import json
from types import SimpleNamespace

import numpy as np
import pytest

from ppaplace.representation import FEATURE_VERSION
from ppaplace.targets import TARGET_CONVENTION
from scripts import train


def paired_samples(circuits=('a', 'b'), groups=6):
    return [dict(circuit_id=c, sample_id=f'{i:03d}_{variant}', group_id=f'pair_{i}',
                 ppa_label=[i, i + 1, 1, 100])
            for c in circuits for i in range(groups) for variant in ('baseline', 'refined')]


def test_grouped_split_is_complete_disjoint_label_blind_and_reproducible():
    samples = paired_samples()
    parts = train.split_samples(samples, 31, .2, .2)
    assert train.split_samples(list(reversed(samples)), 31, .2, .2) == parts
    membership = {r['circuit_id'] + '/' + r['sample_id']: i
                  for i, rows in enumerate(parts) for r in rows}
    assert len(membership) == len(samples)
    for c in ('a', 'b'):
        for group in range(6):
            assert membership[f'{c}/{group:03d}_baseline'] == membership[f'{c}/{group:03d}_refined']
    ids = [set(train.partition_groups({'part': rows})['part']) for rows in parts]
    assert all(not ids[i] & ids[j] for i in range(3) for j in range(i))
    changed = [dict(row, ppa_label=[-1e8, -2e8, 100, 1]) for row in samples]
    other = train.split_samples(changed, 31, .2, .2)
    assert [[r['sample_id'] for r in rows] for rows in other] == [[r['sample_id'] for r in rows] for rows in parts]


def test_three_pairs_allow_two_training_groups_and_one_validation_group():
    parts = train.split_samples(paired_samples(('a',), 3), 42, .15, 0.)
    assert list(map(len, parts)) == [4, 2, 0]
    assert [len(train.partition_groups({'x': p})['x']) for p in parts] == [2, 1, 0]


@pytest.mark.parametrize('groups,test_fraction', [(1, 0.), (2, .2)])
def test_too_few_groups_fail_instead_of_separating_relatives(groups, test_fraction):
    with pytest.raises(ValueError, match='independent placement groups'):
        train.split_samples(paired_samples(('a',), groups), 42, .2, test_fraction)


def test_grouped_circuit_cannot_silently_mix_missing_group_ids():
    samples = paired_samples(('a',), 3)
    samples[0].pop('group_id')
    with pytest.raises(ValueError, match='Every sample'):
        train.split_samples(samples, 42, .15, 0.)


def test_ungrouped_split_retains_exact_existing_behavior():
    samples = [dict(circuit_id=c, sample_id=f'{i:03d}') for c in ('a', 'b') for i in range(20)]
    expected = [[], [], []]
    rng = np.random.default_rng(17)
    for c in ('a', 'b'):
        rows = [s for s in samples if s['circuit_id'] == c]
        order = rng.permutation(20)
        for destination, indices in zip(expected, (order[7:], order[:4], order[4:7])):
            destination.extend(rows[i] for i in indices)
    assert list(train.split_samples(samples, 17, .2, .15)) == expected


def feature_cache(tmp_path, ids, include=True):
    path = tmp_path / 'a.npz'
    payload = dict(node_features=np.zeros((6, 2, 8)), spatial_grid=np.zeros((6, 5, 16, 16)),
        targets=np.zeros((6, 4)), edge_index=np.zeros((2, 0), dtype=int), edge_weights=np.zeros(0),
        sample_ids=np.array([f's{i}' for i in range(6)]), metadata=json.dumps(dict(
            feature_version=FEATURE_VERSION, feature_config={'grid_size': 16},
            circuit='a', split_unit='placement_group')))
    if include:
        payload['group_ids'] = np.array(ids)
    np.savez(path, **payload)
    return path


def test_cache_preserves_group_identity_for_splitting(tmp_path):
    ids = ['p0', 'p0', 'p1', 'p1', 'p2', 'p2']
    rows, _ = train.load_feature_cache(feature_cache(tmp_path, ids), 'a')
    assert [r['group_id'] for r in rows] == ids
    assert list(map(len, train.split_samples(rows, 42, .15, 0.))) == [4, 2, 0]


@pytest.mark.parametrize('ids,include', [([], False), (['p0'], True),
    (range(6), True), (['p0', 'p0', 'p1', 'p1', '', 'p2'], True)])
def test_cache_rejects_missing_or_invalid_group_identity(tmp_path, ids, include):
    with pytest.raises(ValueError, match='group identit'):
        train.load_feature_cache(feature_cache(tmp_path, ids, include), 'a')


@pytest.mark.parametrize('partition,kind', [('validation', 'train'), ('test', 'train'), ('test', 'validation')])
def test_warm_start_tracks_related_examples_across_ancestry(monkeypatch, partition, kind):
    source = dict(feature_version=FEATURE_VERSION, feature_config={},
        target_convention=TARGET_CONVENTION, target_transform='normal_rank',
        split={'train': [], 'validation': [], 'test': []},
        split_groups={'train': [('a', 'recent_train')], 'validation': [('a', 'recent_validation')]},
        training_ancestry={'train': [], 'validation': [],
            'groups': {'train': [('a', 'older_train')], 'validation': [('a', 'older_validation')]}})
    model = SimpleNamespace(model_config={'readout': 'mean'})
    monkeypatch.setattr(train, 'load_predictor', lambda *args: (model, source))
    for age in ('recent', 'older'):
        parts = {'validation': [], 'testing': []}
        parts['testing' if partition == 'test' else partition] = [dict(
            circuit_id='a', sample_id='different_variant_never_seen', group_id=f'{age}_{kind}')]
        with pytest.raises(ValueError, match='placement groups previously used'):
            train.warm_start('source.pt', {}, 'normal_rank', None,
                             parts['validation'], parts['testing'], 'cpu')
    _, _, lineage = train.warm_start('source.pt', {}, 'normal_rank', None, [], [], 'cpu')
    assert lineage['groups']['train'] == [('a', 'older_train'), ('a', 'recent_train')]
