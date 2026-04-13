"""PPAPlace-Refine: post-placement gradient refinement (Algorithm 2)."""

import torch
import numpy as np
from .features import DiffSpatialGrid, DiffNodeFeatures


def refine_placement(model, circuit_data, positions_norm, device='cuda',
                     lr=0.001, steps=30, verbose=True):
    """
    Projected gradient descent on surrogate WNS + TNS.

    Args:
        model: trained PPAPredictor (eval mode).
        circuit_data: dict from load_chipbench_circuit.
        positions_norm: (V, 2) initial normalized macro positions.
        device: torch device.
        lr: learning rate.
        steps: number of gradient steps.
        verbose: print progress.

    Returns:
        dict with 'positions' (refined), 'trajectory' (per-step predictions).
    """
    model.eval()
    sizes = circuit_data['node_features']
    nets = circuit_data['nets']
    edge_index = torch.tensor(circuit_data['edge_index'], dtype=torch.long).to(device)

    # Pre-compute static node features
    pin_counts = np.zeros(len(sizes))
    net_degrees = np.zeros(len(sizes))
    for net in nets:
        seen = set()
        for idx, dx, dy in net:
            pin_counts[idx] += 1
            if idx not in seen:
                net_degrees[idx] += 1
                seen.add(idx)
    pin_counts = torch.tensor(
        pin_counts / max(pin_counts.max(), 1), dtype=torch.float32,
    ).to(device)
    net_degrees = torch.tensor(
        net_degrees / max(net_degrees.max(), 1), dtype=torch.float32,
    ).to(device)

    sizes_t = torch.tensor(sizes, dtype=torch.float32).to(device)

    diff_grid = DiffSpatialGrid().to(device)
    diff_node = DiffNodeFeatures().to(device)

    pos = torch.tensor(positions_norm, dtype=torch.float32, device=device,
                       requires_grad=True)

    trajectory = []
    best_loss = float('inf')
    best_pos = pos.detach().clone()

    for t in range(steps):
        if pos.grad is not None:
            pos.grad.zero_()

        # Compute differentiable features
        net_pin_positions = []
        for net in nets:
            idxs = [idx for idx, _, _ in net]
            dxs = torch.tensor([dx for _, dx, _ in net], device=device)
            dys = torch.tensor([dy for _, _, dy in net], device=device)
            pin_pos = torch.stack([pos[idxs, 0] + dxs, pos[idxs, 1] + dys], dim=1)
            net_pin_positions.append(pin_pos)

        spatial = diff_grid(pos, sizes_t, net_pin_positions)
        node_feat = diff_node(pos, sizes_t, nets, pin_counts, net_degrees)

        pred = model(node_feat.unsqueeze(0), edge_index, spatial.unsqueeze(0))
        loss = pred[0, 0] + pred[0, 1]  # WNS + TNS

        loss.backward()

        step_info = {
            'step': t,
            'loss': loss.item(),
            'WNS': pred[0, 0].item(),
            'TNS': pred[0, 1].item(),
        }
        trajectory.append(step_info)

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_pos = pos.detach().clone()

        if verbose and t % 5 == 0:
            print(f"  Step {t:3d}: WNS={pred[0, 0].item():.4f} "
                  f"TNS={pred[0, 1].item():.4f} grad_norm={pos.grad.norm():.4f}")

        # Projected gradient step
        with torch.no_grad():
            pos -= lr * pos.grad
            pos.clamp_(-1.0, 1.0)

        pos.requires_grad_(True)

    return {
        'positions': best_pos.cpu().numpy(),
        'trajectory': trajectory,
    }
