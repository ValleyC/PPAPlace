import pytest
import torch

from ppaplace.checkpoint import predictor_from_checkpoint
from ppaplace.model import PPAPredictor


def inputs():
    torch.manual_seed(19)
    return (torch.randn(2, 5, 8),
            torch.tensor([[0, 1, 2, 3, 4, 0], [1, 2, 3, 4, 0, 4]]),
            torch.randn(2, 5, 16, 16), torch.arange(1., 7.))


def model(readout='mean'):
    return PPAPredictor(hidden_dim=16, embed_dim=24, n_gat_layers=2,
                        dropout=0., readout=readout).eval()


def test_old_config_preserves_original_mean_forward():
    nodes, edges, grids, weights = inputs()
    original = model()
    config = dict(original.model_config)
    config.pop('readout')
    loaded = predictor_from_checkpoint(dict(model_config=config,
        model_state_dict=original.state_dict()))
    # Independently spell out the old per-sample graph and average-CNN path.
    expected = []
    for node, grid in zip(nodes, grids):
        h = original.node_encoder(node)
        for gat in original.gat_layers:
            h = original.gat_act(gat(h, edges, weights))
        graph = original.graph_proj(h.mean(0, keepdim=True))
        spatial = original.spatial_proj(original.cnn(grid[None]).flatten(1))
        expected.append(original.mlp(torch.cat([graph, spatial], 1))[0])
    torch.testing.assert_close(loaded(nodes, edges, grids, weights), torch.stack(expected))
    assert loaded.readout == 'mean'


@pytest.mark.parametrize('readout', ['mean', 'mean_max'])
def test_readout_roundtrip_batching_and_coordinate_gradients(readout):
    nodes, edges, grids, weights = inputs()
    network = model(readout)
    loaded = predictor_from_checkpoint(dict(model_config=network.model_config,
                                            model_state_dict=network.state_dict()))
    nodes.requires_grad_()
    grids.requires_grad_()
    batched = loaded(nodes, edges, grids, weights)
    assert batched.shape == (2, 4)
    torch.testing.assert_close(batched, network(nodes, edges, grids, weights))
    separate = torch.stack([loaded(n, edges, g, weights) for n, g in zip(nodes, grids)])
    torch.testing.assert_close(batched, separate, atol=1e-6, rtol=1e-5)
    batched[:, :2].sum().backward()
    for gradient in (nodes.grad, grids.grad):
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert loaded.model_config['readout'] == readout


def test_mean_max_passes_both_statistics_to_each_projection():
    nodes, edges, grids, weights = inputs()
    network = model('mean_max')
    observed = {}
    hooks = [network.graph_proj.register_forward_pre_hook(
        lambda _, values: observed.update(graph=values[0])),
        network.spatial_proj.register_forward_pre_hook(
        lambda _, values: observed.update(spatial=values[0]))]
    network(nodes, edges, grids, weights)
    for hook in hooks:
        hook.remove()
    for index in range(2):
        h = network.node_encoder(nodes[index])
        for gat in network.gat_layers:
            h = network.gat_act(gat(h, edges, weights))
        torch.testing.assert_close(observed['graph'][index],
                                   torch.cat([h.mean(0), h.amax(0)]))
    spatial = network.cnn[:-1](grids)
    torch.testing.assert_close(observed['spatial'],
        torch.cat([spatial.mean((2, 3)), spatial.amax((2, 3))], 1))


def test_unknown_readout_rejected():
    with pytest.raises(ValueError, match='readout'):
        model('maximum_only')
