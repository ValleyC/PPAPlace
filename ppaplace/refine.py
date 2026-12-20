"""Gradient refinement with the checkpoint's complete placement features."""

import torch
from .checkpoint import require_cost_model
from .representation import FEATURE_VERSION, PlacementFeatures


def refine_placement(model, circuit_data, positions_norm, device='cuda',
                     lr=0.001, steps=30, verbose=True, placement_state=None,
                     max_displacement=0.05):
    require_cost_model(model)
    if getattr(model, 'feature_version', None) != FEATURE_VERSION:
        raise ValueError('Checkpoint does not use the shared mixed-size representation')
    if placement_state is None:
        raise ValueError('A complete input DEF placement_state is required for refinement')
    if steps < 0 or lr <= 0 or max_displacement < 0:
        raise ValueError('Invalid refinement steps, learning rate, or displacement')
    model.eval()
    features = PlacementFeatures(placement_state, circuit_data,
                                **getattr(model, 'feature_config', {})).to(device)
    edges = torch.as_tensor(circuit_data['edge_index'], device=device, dtype=torch.long)
    weights = torch.as_tensor(circuit_data['edge_weights'], device=device, dtype=torch.float32)
    initial = torch.as_tensor(positions_norm, dtype=torch.float32, device=device)
    sizes = features.sizes[features.macro_indices]
    lower = torch.maximum(-1 + sizes / 2, initial - max_displacement)
    upper = torch.minimum(1 - sizes / 2, initial + max_displacement)
    if (lower > upper).any():
        raise ValueError('Input macros cannot fit inside the floorplan trust region')
    position = initial.detach().clone().requires_grad_(True)
    best_position, best_loss, best_step = position.detach().clone(), float('inf'), 0
    trajectory = []
    for step in range(steps + 1):
        node, grid = features(macro_positions=position)
        prediction = model(node, edges, grid, weights)
        loss = prediction[0] + prediction[1]
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite refinement prediction')
        info = dict(step=step, loss=float(loss.detach()),
                    WNS_cost=float(prediction[0].detach()), TNS_cost=float(prediction[1].detach()))
        trajectory.append(info)
        if info['loss'] < best_loss:
            best_loss, best_step = info['loss'], step
            best_position = position.detach().clone()
        if verbose and step % 5 == 0:
            print(f'Refinement step={step} normalized_timing_cost={info["loss"]:.6f}', flush=True)
        if step == steps:
            break
        gradient, = torch.autograd.grad(loss, position)
        if not torch.isfinite(gradient).all():
            raise FloatingPointError('Non-finite placement gradient')
        with torch.no_grad():
            position = torch.minimum(torch.maximum(position - lr * gradient, lower), upper)
        position.requires_grad_(True)
    return dict(positions=best_position.cpu().numpy(), trajectory=trajectory,
                best_step=best_step, best_loss=best_loss,
                initial_loss=trajectory[0]['loss'])
