import numpy as np


import pytest


import torch


from ppaplace.model import PPAPredictor


from ppaplace.representation import PlacementFeatures, extract_features


from ppaplace.targets import fit_normalization, normalize_targets, ranking_metrics, to_costs


from scripts.train import split_samples


def test_normal_rank_targets_are_training_only_monotone_and_outlier_robust():
    from ppaplace.targets import normal_rank_targets
    raw = torch.tensor([[-1., -5., 1., 100.], [-2., -5., 2., 100.],
                        [-1e9, -5., 3., 100.]], dtype=torch.float64)
    transformed = normal_rank_targets(raw)
    assert transformed[:, 0].tolist() == pytest.approx([-.967421566, 0., .967421566])
    assert torch.equal(transformed[:, 1], torch.zeros(3))
    assert torch.equal(transformed[:, 3], torch.zeros(3))
    perturbed = raw.clone()
    perturbed[2, 0] = -1e30
    torch.testing.assert_close(normal_rank_targets(perturbed), transformed)
    training_only = normal_rank_targets(raw[:2])
    assert training_only[:, 0].tolist() == pytest.approx([-.67448975, .67448975])


def test_soft_blockage_handling_retains_hard_and_routing_constraints():
    from ppaplace.data import remove_soft_placement_blockages
    text = ('VERSION 5.8 ;\nBLOCKAGES 3 ;\n'
            '- PLACEMENT + SOFT RECT ( 0 0 ) ( 100 100 ) ;\n'
            '- PLACEMENT RECT ( 200 0 ) ( 300 100 ) ;\n'
            '- LAYER metal3 RECT ( 400 0 ) ( 500 100 ) ;\n'
            'END BLOCKAGES\nEND DESIGN\n')
    cleaned, count = remove_soft_placement_blockages(text)
    assert count == 1 and 'BLOCKAGES 2 ;' in cleaned and '+ SOFT' not in cleaned
    assert '- PLACEMENT RECT ( 200 0 ) ( 300 100 ) ;' in cleaned
    assert '- LAYER metal3 RECT ( 400 0 ) ( 500 100 ) ;' in cleaned
    assert remove_soft_placement_blockages(cleaned) == (cleaned, 0)
    with pytest.raises(ValueError, match='every'):
        remove_soft_placement_blockages(text.replace('BLOCKAGES 3', 'BLOCKAGES 4'))


def test_lef_paths_remain_valid_when_dreamplace_changes_working_directory(tmp_path, monkeypatch):
    from pathlib import Path
    from scripts.generate_data import order_lef_files
    lef_dir = tmp_path / 'benchmark with spaces' / 'lef'
    lef_dir.mkdir(parents=True)
    names = ['ram.lef', 'Nangate.tech.lef', 'Nangate.macro.mod.lef']
    for name in names:
        (lef_dir / name).write_text('VERSION 5.8 ;\nEND LIBRARY\n')
    monkeypatch.chdir(tmp_path)
    paths = order_lef_files('benchmark with spaces/lef')
    assert [Path(path).name for path in paths] == [names[1], names[2], names[0]]
    assert all(Path(path).is_absolute() for path in paths)
    dreamplace_dir = tmp_path / 'dreamplace'
    dreamplace_dir.mkdir()
    monkeypatch.chdir(dreamplace_dir)
    assert all(Path(path).is_file() for path in paths)


def test_refinement_export_audit_rejects_changed_cells_or_illegal_macros():
    from copy import deepcopy
    from scripts.verify_refinement_export import compare_states
    positions = np.array([[-.5, 0.], [.5, 0.], [0., .5]])
    sizes = np.array([[.2, .2], [.2, .2], [.01, .01]])
    before = dict(component_positions=positions, component_sizes=sizes,
                  component_is_macro=np.array([True, True, False]),
                  component_orientations=['N', 'S', 'N'], macro_positions=positions[:2].copy(),
                  macro_sizes=sizes[:2].copy(), macro_def_fixed_record_count=2)
    after = deepcopy(before)
    after['macro_positions'][0, 0] += .01
    after['component_positions'][0, 0] += .01
    assert compare_states(before, after)['moving_macros'] == 1
    with pytest.raises(ValueError, match='displacement limit'):
        compare_states(before, after, .005)
    for field, change, message in [
        ('component_positions', lambda value: value.__setitem__((2, 0), .1), 'standard-cell'),
        ('component_orientations', lambda value: value.__setitem__(0, 'S'), 'orientations'),
        ('macro_positions', lambda value: value.__setitem__((0, 0), -1.), 'illegal'),
    ]:
        bad = deepcopy(after)
        change(bad[field])
        with pytest.raises(ValueError, match=message):
            compare_states(before, bad)
    bad = deepcopy(after)
    bad['macro_def_fixed_record_count'] = 1
    with pytest.raises(ValueError, match='fix every macro'):
        compare_states(before, bad)


def test_refinement_export_audit_allows_one_export_grid_step_only():
    from copy import deepcopy
    from ppaplace.data import EXPORT_GRID, export_grid_tolerance
    from scripts.verify_refinement_export import compare_states
    bbox = (0., 0., 2_000_000., 3_000_000.)
    step = export_grid_tolerance(bbox)
    assert step == pytest.approx(2. * EXPORT_GRID / 2_000_000. + 4 * np.finfo(np.float32).eps)
    positions = np.array([[-.5, 0.], [.5, 0.], [0., .5]])
    sizes = np.array([[.2, .2], [.2, .2], [.01, .01]])
    before = dict(component_positions=positions, component_sizes=sizes,
                  component_is_macro=np.array([True, True, False]),
                  component_orientations=['N', 'S', 'N'], macro_positions=positions[:2].copy(),
                  macro_sizes=sizes[:2].copy(), macro_def_fixed_record_count=2)
    snapped = deepcopy(before)
    snapped['macro_positions'][0, 0] += .05 + step / 2     # on the limit, then rounded outward
    with pytest.raises(ValueError, match='displacement limit'):
        compare_states(before, snapped, .05)
    assert compare_states(before, snapped, .05, step)['displacement_tolerance'] == step
    snapped['macro_positions'][0, 0] += step
    with pytest.raises(ValueError, match='displacement limit'):
        compare_states(before, snapped, .05, step)


def test_legalization_keeps_hard_original_trust_region():
    from ppaplace.legalize import is_legal, legalize
    initial = np.array([[-.2, 0.], [.2, 0.]])
    sizes = np.full((2, 2), .4)
    target = np.array([[0., 0.], [0., 0.]])
    result = legalize(target, sizes, reference_positions=initial, max_displacement=.05)
    assert result is not None and is_legal(result, sizes)
    assert np.max(np.abs(result - initial)) <= .05 + 1e-9
    assert legalize(target, sizes, max_displacement=0) is None


def test_legalizer_odd_grid_sizes_stay_inside_boundary_and_preserve_legal_input():
    from ppaplace.legalize import is_legal, legalize
    sizes = np.array([[.4002, .4002]])
    result = legalize(np.array([[-1., -1.]]), sizes)
    assert result is not None and is_legal(result, sizes)
    legal_input = np.array([[.123456, .234567]])
    np.testing.assert_array_equal(legalize(legal_input, sizes), legal_input)


def test_constant_area_normalization_is_exact():
    raw = torch.tensor([[-3., -50., .1, 2790670.]]).repeat(500, 1)
    raw[:, 0] = torch.linspace(-5., -1., 500)
    mean, std = fit_normalization(raw)
    normalized = normalize_targets(raw, mean, std)
    assert torch.equal(normalized[:, 3], torch.zeros(500))
    assert torch.isfinite(normalized).all()
    assert normalized.abs().max() < 2
    assert normalized[0, 0] > normalized[-1, 0]


def test_statistics_fit_only_training_and_preserve_real_small_variance():
    raw = torch.tensor([[-3., -10., .1, 2790670.], [-2., -5., .10000001, 2790670.]], dtype=torch.float64)
    mean, std = fit_normalization(raw)
    normalized = normalize_targets(raw, mean, std)
    assert normalized[:, 2].tolist() == pytest.approx([-1, 1], abs=1e-6)
    held_out = raw[:1].clone()
    held_out[0, 0] = -1
    assert normalize_targets(held_out, mean, std)[0, 0] == -3


def test_top_five_prefers_less_negative_timing_and_handles_small_sets():
    raw = np.array([[-9, -20, 3, 5], [-3, -10, 2, 5], [-1, -1, 1, 5]], dtype=float)
    result = ranking_metrics(raw, to_costs(raw), top_k=1)
    assert result['WNS']['selected_indices'] == [2]
    assert result['TNS']['selected_indices'] == [2]
    assert result['WNS']['spearman_rho'] == 1
    assert result['Area']['spearman_rho'] is None
    assert ranking_metrics(raw, to_costs(raw))['WNS']['top5_acc'] == 1


def synthetic_placement():
    placement = dict(component_positions=np.array([[-.45, -.1], [.3, .25], [0, -.55]], dtype=np.float32),
        component_sizes=np.array([[.25, .35], [.05, .04], [.04, .06]], dtype=np.float32),
        component_is_macro=np.array([True, False, False]),
        pin_positions=np.array([[-.4, -.1], [.3, .25], [0, -.55], [.8, .9]], dtype=np.float32),
        pin_net_ids=np.array([0, 0, 1, 1]), net_count=2)
    circuit = {'_macro_component_indices': np.array([0]),
               '_full_net_pin_component_indices': np.array([0, 1, 2, -1])}
    return placement, circuit


def test_preprocessing_and_gradient_path_are_identical_and_cells_matter():
    placement, circuit = synthetic_placement()
    module = PlacementFeatures(placement, circuit, grid_size=8, chunk_size=2)
    positions = module.base_positions.clone().requires_grad_(True)
    node, grid = module(component_positions=positions)
    ref_node, ref_grid = extract_features(placement, circuit, grid_size=8, chunk_size=2)
    np.testing.assert_allclose(node.detach(), ref_node, atol=1e-7)
    np.testing.assert_allclose(grid.detach(), ref_grid, atol=1e-7)
    weights = torch.arange(grid.numel()).reshape_as(grid).float() / grid.numel()
    loss = (grid * weights).sum() + node.sum()
    loss.backward()
    assert torch.isfinite(positions.grad).all()
    assert torch.linalg.vector_norm(positions.grad[0]) > 0
    assert torch.linalg.vector_norm(positions.grad[1:]) > 0
    moved = positions.detach().clone()
    moved[1] += .1
    assert not torch.allclose(module(component_positions=moved)[1], grid)


def test_smooth_feature_gradient_matches_finite_difference():
    placement, circuit = synthetic_placement()
    module = PlacementFeatures(placement, circuit, grid_size=8).double()
    p = module.base_positions.clone().requires_grad_(True)
    def loss(x):
        n, g = module(component_positions=x)
        return n.square().sum() + (g * torch.arange(g.numel(), dtype=g.dtype).reshape_as(g) / g.numel()).sum()
    grad = torch.autograd.grad(loss(p), p)[0]
    eps = 1e-5
    for i, j in [(0, 0), (0, 1), (1, 0)]:
        positive, negative = p.detach().clone(), p.detach().clone()
        positive[i, j] += eps
        negative[i, j] -= eps
        finite = (loss(positive) - loss(negative)) / (2 * eps)
        torch.testing.assert_close(grad[i, j], finite, atol=1e-5, rtol=1e-4)


def test_batched_graph_matches_single_graph_and_cnn_downsamples():
    torch.manual_seed(7)
    model = PPAPredictor(hidden_dim=16, embed_dim=24, n_gat_layers=2, dropout=0).eval()
    node, grid = torch.randn(3, 4, 8), torch.randn(3, 5, 32, 32)
    edges = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    weights = torch.ones(6)
    with torch.no_grad():
        batch = model(node, edges, grid, weights)
        singles = torch.stack([model(n, edges, g, weights) for n, g in zip(node, grid)])
    torch.testing.assert_close(batch, singles, atol=1e-6, rtol=1e-5)
    assert model.cnn[0](grid).shape[-2:] == (16, 16)
    assert model.cnn[4](model.cnn[:4](grid)).shape[-2:] == (4, 4)


def test_split_is_disjoint_reproducible_and_independent_of_targets():
    data = [dict(circuit_id=c, sample_id=str(i), ppa_label=i) for c in ('a', 'b') for i in range(30)]
    split = split_samples(data, 42, .2, .2)
    ids = [{(s['circuit_id'], s['sample_id']) for s in part} for part in split]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert len(set.union(*ids)) == 60
    assert split_samples(list(reversed(data)), 42, .2, .2) == split


def test_multiline_def_export_updates_macros_and_preserves_cells(tmp_path):
    from ppaplace.data import write_placement_def
    source = tmp_path / 'source.def'
    source.write_text('''VERSION 5.8 ;
COMPONENTS 2 ;
- m0 RAM
  + SOURCE NETLIST
  + PLACED ( 10 20 ) FN ;
- cell CELL
  + PLACED ( 45 55 ) N ;
END COMPONENTS
END DESIGN
''')
    data = dict(_macro_names=['m0'], _norm_bbox=(0, 0, 100, 100),
                _sizes_def=np.array([[20, 20]]), _pre_place_def=str(source))
    output = tmp_path / 'result.def'
    write_placement_def(data, np.array([[.2, .2]]), str(output), str(source))
    result = output.read_text()
    assert '+ FIXED ( 50 50 ) FN' in result
    assert '- cell CELL\n  + PLACED ( 45 55 ) N ;' in result
    assert source.read_text().count('PLACED') == 2


def test_checkpoint_preserves_architecture_and_prediction_semantics(tmp_path):
    from ppaplace.checkpoint import load_predictor
    from ppaplace.representation import FEATURE_VERSION
    from ppaplace.targets import TARGET_CONVENTION
    model = PPAPredictor(hidden_dim=16, embed_dim=24, n_gat_layers=1, dropout=0)
    path = tmp_path / 'predictor.pt'
    torch.save(dict(model_state_dict=model.state_dict(), model_config=model.model_config,
                    feature_version=FEATURE_VERSION, target_convention=TARGET_CONVENTION,
                    feature_config={'grid_size': 8}), path)
    restored, checkpoint = load_predictor(path)
    assert restored.cnn[0].stride == (2, 2)
    assert restored.feature_version == FEATURE_VERSION
    assert restored.target_convention == TARGET_CONVENTION
    assert restored.feature_config == {'grid_size': 8}


def test_refinement_and_coopt_use_same_context_and_cost(tmp_path):
    from ppaplace.refine import refine_placement
    from ppaplace.coopt import PPACoObjective
    from ppaplace.representation import FEATURE_VERSION
    from ppaplace.targets import TARGET_CONVENTION
    placement, circuit = synthetic_placement()
    circuit.update(edge_index=np.empty((2, 0), dtype=np.int64), edge_weights=np.empty(0))
    torch.manual_seed(1)
    model = PPAPredictor(hidden_dim=16, embed_dim=24, n_gat_layers=1, dropout=0).eval()
    model.feature_version, model.target_convention = FEATURE_VERSION, TARGET_CONVENTION
    model.feature_config = {'grid_size': 8}
    initial = placement['component_positions'][:1]
    result = refine_placement(model, circuit, initial, 'cpu', steps=3,
                              verbose=False, placement_state=placement)
    assert result['best_loss'] <= result['initial_loss']
    assert np.max(np.abs(result['positions'] - initial)) <= .05
    coopt = PPACoObjective(model, circuit, 'cpu', warmup_iters=0, total_iters=1,
                           lambda_target=1, eval_every=1, placement_state=placement)
    loss, gradient = coopt.compute_ppa_loss(torch.tensor(initial), 1)
    assert loss == pytest.approx(result['initial_loss'], abs=1e-6)
    assert torch.isfinite(gradient).all()


def test_missing_label_is_not_silently_interpreted_as_perfect_timing(tmp_path):
    import json
    from ppaplace.data import load_grt_json
    label = tmp_path / 'label.json'
    label.write_text(json.dumps({'globalroute__timing__setup__ws': -1.0}))
    with pytest.raises(ValueError, match='Missing TNS'):
        load_grt_json(str(label))


def test_core_area_is_not_silently_replaced_by_die_area(tmp_path):
    import json
    from ppaplace.data import load_grt_json
    path = tmp_path / 'labels.json'
    metrics = {'globalroute__timing__setup__ws': -1.,
               'globalroute__timing__setup__tns': -10.,
               'globalroute__power__total': .5,
               'globalroute__design__die__area': 100.}
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match='Missing Area'):
        load_grt_json(str(path))
    metrics['globalroute__design__core__area'] = 80.
    path.write_text(json.dumps(metrics))
    assert load_grt_json(str(path))['Area'] == 80.


def test_logistic_rank_loss_moves_tied_predictions_toward_correct_order():
    from ppaplace.loss import PPALoss
    predictions = torch.zeros((2, 4), requires_grad=True)
    targets = torch.tensor([[2., 3., 1., 0.], [-2., -3., -1., 0.]])
    _, _, ranking = PPALoss(ranking='logistic')(predictions, targets)
    gradient, = torch.autograd.grad(ranking, predictions)
    assert (gradient[0, :3] < 0).all()
    assert (gradient[1, :3] > 0).all()
    assert torch.equal(gradient[:, 3], torch.zeros(2))


def test_grt_output_requires_complete_finite_metrics_and_completed_artifacts(tmp_path):
    import json
    from scripts.check_grt_output import FIELDS, validate_output
    path = tmp_path / 'metrics.json'
    values = dict(zip(FIELDS.values(), [-1., -20., .5, 100.]))
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match='Missing completed'):
        validate_output(path, tmp_path)
    for name in ('5_1_grt.odb', '5_1_grt.sdc', 'route.guide'):
        (tmp_path / name).write_text('native stage artifact')
    assert validate_output(path, tmp_path)['WNS'] == -1.
    values['globalroute__flow__errors__count'] = 1
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match='Flow reports errors'):
        validate_output(path, tmp_path)
    values.pop('globalroute__flow__errors__count')
    values[FIELDS['TNS']] = float('nan')
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match='Non-finite TNS'):
        validate_output(path, tmp_path)
    values.pop(FIELDS['TNS'])
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError, match='Missing or invalid TNS'):
        validate_output(path, tmp_path)


def test_ensemble_checkpoint_mean_and_coordinate_gradient_match_members(tmp_path):
    from ppaplace.checkpoint import load_predictor, predictor_from_checkpoint
    from scripts.export_portable_checkpoint import export_checkpoint
    from ppaplace.representation import FEATURE_VERSION
    from ppaplace.targets import TARGET_CONVENTION
    metadata = dict(feature_version=FEATURE_VERSION, feature_config={'grid_size': 8},
                    target_convention=TARGET_CONVENTION, norm_stats={},
                    split={'train': [], 'validation': [], 'test': []})
    members = []
    for seed in (14, 15):
        torch.manual_seed(seed)
        model = PPAPredictor(hidden_dim=16, embed_dim=24, n_gat_layers=1, dropout=0.)
        members.append(dict(metadata, model_config=model.model_config,
                            model_state_dict=model.state_dict(), training_args={'cache_dir': tmp_path}))
    path = tmp_path / 'ensemble.pt'
    torch.save(dict(metadata, ensemble_members=members), path)
    portable_path = tmp_path / 'portable.pt'
    report = export_checkpoint(path, portable_path)
    assert report['parameters_identical'] is True
    ensemble, exported = load_predictor(portable_path)
    assert exported['ensemble_members'][0]['training_args']['cache_dir'] == str(tmp_path)
    assert torch.load(path, weights_only=False)['ensemble_members'][0]['training_args']['cache_dir'] == tmp_path
    with pytest.raises(ValueError, match='new destination'):
        export_checkpoint(path, portable_path)
    with pytest.raises(ValueError, match='new destination'):
        export_checkpoint(path, path)
    node = torch.randn(4, 8, requires_grad=True)
    grid = torch.randn(5, 8, 8, requires_grad=True)
    edges = torch.tensor([[0, 1, 2], [1, 2, 3]])
    actual = ensemble(node, edges, grid)
    expected = torch.stack([predictor_from_checkpoint(m)(node, edges, grid) for m in members]).mean(0)
    torch.testing.assert_close(actual, expected)
    grad_actual = torch.autograd.grad(actual.sum(), (node, grid), retain_graph=True)
    grad_expected = torch.autograd.grad(expected.sum(), (node, grid))
    for observed, reference in zip(grad_actual, grad_expected):
        torch.testing.assert_close(observed, reference)
    members[1]['target_transform'] = 'normal_rank'
    torch.save(dict(metadata, ensemble_members=members), path)
    with pytest.raises(ValueError, match='target transforms differ'):
        load_predictor(path)


def test_portable_checkpoint_preserves_state_dict_versions_and_path_semantics():
    from pathlib import PurePosixPath, PureWindowsPath
    from ppaplace.checkpoint import portable_checkpoint, portable_metadata
    model = PPAPredictor(hidden_dim=16, embed_dim=24, n_gat_layers=1)
    state = model.state_dict()
    args = dict(cache_dir=PurePosixPath('/data/features'),
                nested=[PureWindowsPath('D:/data'), (PurePosixPath('/output'), 42)])
    checkpoint = dict(model_state_dict=state, training_args=args)
    exported = portable_checkpoint(checkpoint)
    assert exported is not checkpoint
    assert exported['model_state_dict'] is state
    assert exported['model_state_dict']._metadata == state._metadata
    assert isinstance(checkpoint['training_args']['cache_dir'], PurePosixPath)
    assert exported['training_args'] == {
        'cache_dir': '/data/features', 'nested': ['D:\\data', ('/output', 42)]}
    assert portable_metadata(exported['training_args']) == exported['training_args']
