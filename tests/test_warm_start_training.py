import copy
import json
import sys

import numpy as np
import pytest
import torch

from ppaplace.model import PPAPredictor
from ppaplace.representation import FEATURE_VERSION
from ppaplace.targets import TARGET_CONVENTION
from scripts import train


def checkpoint(tmp_path, **updates):
    torch.manual_seed(21)
    model = PPAPredictor(hidden_dim=16, embed_dim=24, n_gat_layers=1,
                         dropout=0., readout='mean_max').eval()
    payload = dict(model_config=model.model_config, model_state_dict=model.state_dict(),
        feature_version=FEATURE_VERSION, feature_config={'grid_size': 16},
        target_convention=TARGET_CONVENTION, target_transform='normal_rank',
        epoch=25, split={'train': [('old', 'train')],
                         'validation': [('old', 'val')], 'test': [('old', 'test')]})
    payload.update(updates)
    path = tmp_path / 'source.pt'
    torch.save(payload, path)
    return path, payload, model


def load(path, validation=(), testing=(), **overrides):
    args = dict(feature_config={'grid_size': 16}, target_transform='normal_rank',
                readout=None, validation=validation, testing=testing, device='cpu')
    args.update(overrides)
    return train.warm_start(path, **args)


def sample(circuit, name):
    return dict(circuit_id=circuit, sample_id=name)


def test_warm_start_preserves_weights_architecture_and_source(tmp_path):
    path, payload, original = checkpoint(tmp_path)
    before = path.read_bytes()
    model, metadata, ancestry = load(path)
    assert model.model_config == original.model_config
    assert metadata['source_epoch'] == 25 and not metadata['optimizer_state_reused']
    assert ancestry == {'train': [('old', 'train')], 'validation': [('old', 'val')]}
    for name, value in model.state_dict().items():
        assert torch.equal(value, payload['model_state_dict'][name])
    nodes, grid = torch.randn(2, 8), torch.randn(5, 16, 16)
    edges, weights = torch.tensor([[0, 1], [1, 0]]), torch.ones(2)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = model(nodes, edges, grid, weights).square().sum()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    optimizer.step()
    assert any(not torch.equal(value, payload['model_state_dict'][name])
               for name, value in model.state_dict().items())
    assert path.read_bytes() == before


@pytest.mark.parametrize('update', [
    {'feature_version': 'static_legacy'},
    {'feature_config': {'grid_size': 64}},
    {'target_convention': 'raw_legacy'},
    {'target_transform': 'standardize'},
])
def test_warm_start_rejects_changed_semantics(tmp_path, update):
    path, _, _ = checkpoint(tmp_path, **update)
    with pytest.raises(ValueError, match='semantics'):
        load(path)


def test_warm_start_requires_matching_readout_and_partitions(tmp_path):
    path, _, _ = checkpoint(tmp_path)
    with pytest.raises(ValueError, match='readout'):
        load(path, readout='mean')
    path, _, _ = checkpoint(tmp_path, split={})
    with pytest.raises(ValueError, match='partitions'):
        load(path)


def test_warm_start_rejects_ensemble_initialization(monkeypatch):
    monkeypatch.setattr(train, 'load_predictor',
                        lambda *args: (None, {'ensemble_members': []}))
    with pytest.raises(ValueError, match='individual ensemble members'):
        load('unused.pt')


def test_warm_start_prevents_current_and_ancestral_training_leakage(tmp_path):
    path, _, _ = checkpoint(tmp_path, training_ancestry={
        'train': [('ancestor', 'train')], 'validation': [('ancestor', 'val')]})
    for circuit in ('old', 'ancestor'):
        with pytest.raises(ValueError, match='Validation contains'):
            load(path, validation=[sample(circuit, 'train')])
        for name in ('train', 'val'):
            with pytest.raises(ValueError, match='Test contains'):
                load(path, testing=[sample(circuit, name)])
    _, _, ancestry = load(path, validation=[sample('old', 'val')],
                           testing=[sample('old', 'test')])
    assert ancestry['train'] == [('ancestor', 'train'), ('old', 'train')]


def test_warm_start_carries_prior_model_selection_exposure(tmp_path):
    path, _, _ = checkpoint(tmp_path, native_adaptation_selection=dict(
        validation_ids=[('native', 'chosen_using_this')],
        validation_groups=[('native', 'paired_group')]))
    with pytest.raises(ValueError, match='Test contains examples'):
        load(path, testing=[sample('native', 'chosen_using_this')])
    sibling = dict(circuit_id='native', sample_id='unseen_sibling', group_id='paired_group')
    with pytest.raises(ValueError, match='Test contains placement groups'):
        load(path, testing=[sibling])
    _, _, ancestry = load(path)
    assert ('native', 'chosen_using_this') in ancestry['validation']
    assert ancestry['groups']['validation'] == [('native', 'paired_group')]


@pytest.mark.parametrize('scores,expected_epoch', [
    ([.7, .2, .4], 0), ([.4, .4, .3], 0), ([.2, .7, .5], 1),
])
def test_cli_selects_against_pretrained_epoch_zero(tmp_path, monkeypatch, scores, expected_epoch):
    path, payload, _ = checkpoint(tmp_path)
    initial_state = copy.deepcopy(payload['model_state_dict'])
    source_bytes = path.read_bytes()
    output = tmp_path / 'adapted.pt'
    records = [dict(node_features=np.ones((2, 8)), spatial_grid=np.ones((5, 16, 16)),
        ppa_label=np.array([-i - 1., -10 * i - 1., 1 + i * .01, 100.]),
        edge_index=np.array([[0, 1], [1, 0]]), edge_weights=np.ones(2),
        circuit_id='new', sample_id=f's{i}', group_id=f'pair{i // 2}') for i in range(12)]
    monkeypatch.setattr(train, 'load_feature_cache',
                        lambda *args: (records, {'grid_size': 16}))
    epoch_scores = iter(scores)

    def evaluate(*args, **kwargs):
        rho = next(epoch_scores)
        return {'new': {name: {'spearman_rho': rho, 'constant_target': False}
                        for name in ('WNS', 'TNS')}}

    def training(model, ct, ns, optimizer, *args):
        # Controlled bad/better updates test checkpoint selection, not model quality.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(1.)
        optimizer.step()
        return 1.

    monkeypatch.setattr(train, 'evaluate_groups', evaluate)
    monkeypatch.setattr(train, 'train_epoch', training)
    monkeypatch.setattr(sys, 'argv', ['train.py', '--circuits', 'new',
        '--cache_dir', str(tmp_path), '--initialize_from', str(path),
        '--target_transform', 'normal_rank', '--save', str(output), '--epochs', '2',
        '--eval_every', '1', '--test_fraction', '0', '--threads', '1', '--device', 'cpu'])
    train.main()
    saved = torch.load(output, weights_only=False)
    assert saved['epoch'] == expected_epoch
    assert saved['model_config']['readout'] == 'mean_max'
    assert saved['training_ancestry']['train'] == [('old', 'train')]
    assert set(map(tuple, saved['split_groups']['train'])).isdisjoint(
        set(map(tuple, saved['split_groups']['validation'])))
    assert len(saved['split_groups']['train']) == 5
    assert len(saved['split_groups']['validation']) == 1
    assert saved['initialization']['checkpoint'] == str(path.resolve())
    assert saved['validation_score'] == scores[expected_epoch]
    for name, value in saved['model_state_dict'].items():
        torch.testing.assert_close(value, initial_state[name] + expected_epoch)
    history = json.loads(output.with_suffix('.history.json').read_text())
    assert [entry['epoch'] for entry in history] == [0, 1, 2]
    assert history[0]['loss'] is None
    assert path.read_bytes() == source_bytes


@pytest.mark.parametrize('extra', [[], ['--mode', 'loco']])
def test_cli_rejects_source_overwrite_and_shared_loco(tmp_path, monkeypatch, extra):
    path, _, _ = checkpoint(tmp_path)
    before = path.read_bytes()
    monkeypatch.setattr(sys, 'argv', ['train.py', '--circuits', 'a,b',
        '--initialize_from', str(path), '--save', str(path), *extra])
    with pytest.raises(SystemExit):
        train.main()
    assert path.read_bytes() == before
