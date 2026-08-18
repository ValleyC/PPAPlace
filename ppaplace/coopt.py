"""
PPAPlace-CoOpt: surrogate co-objective for DREAMPlace (Algorithm 1).

Injects the differentiable PPA surrogate into DREAMPlace's analytical
placement loop as a third objective alongside wirelength and density.

Usage requires a patched DREAMPlace installation. See docs/SETUP_DREAMPLACE.md.
"""

import torch
import numpy as np
from .features import DiffSpatialGrid, DiffNodeFeatures


class PPACoObjective:
    """
    Wraps the trained surrogate as a co-objective for DREAMPlace.

    After warmup_iters iterations, computes PPA loss from current positions
    and returns the gradient scaled by lambda_ppa. The lambda ramps linearly
    from 0 to lambda_target over the remaining iterations.
    """

    def __init__(self, model, circuit_data, device='cuda',
                 warmup_iters=200, total_iters=1000, lambda_target=0.01,
                 eval_every=10):
        self.model = model
        self.model.eval()
        self.circuit_data = circuit_data
        self.device = device
        self.warmup_iters = warmup_iters
        self.total_iters = total_iters
        self.lambda_target = lambda_target
        self.eval_every = eval_every

        self.sizes_t = torch.tensor(
            circuit_data['node_features'], dtype=torch.float32,
        ).to(device)
        self.edge_index = torch.tensor(
            circuit_data['edge_index'], dtype=torch.long,
        ).to(device)
        self.edge_weight = torch.tensor(
            circuit_data['edge_weights'], dtype=torch.float32,
        ).to(device)
        self.nets = circuit_data['nets']

        # Pre-compute static features
        N = len(circuit_data['node_features'])
        pin_counts = np.zeros(N)
        net_degrees = np.zeros(N)
        for net in self.nets:
            seen = set()
            for idx, dx, dy in net:
                pin_counts[idx] += 1
                if idx not in seen:
                    net_degrees[idx] += 1
                    seen.add(idx)
        self.pin_counts = torch.tensor(
            pin_counts / max(pin_counts.max(), 1), dtype=torch.float32,
        ).to(device)
        self.net_degrees = torch.tensor(
            net_degrees / max(net_degrees.max(), 1), dtype=torch.float32,
        ).to(device)

        self.diff_grid = DiffSpatialGrid().to(device)
        self.diff_node = DiffNodeFeatures().to(device)

    def get_lambda(self, iteration):
        """Linear ramp from 0 to lambda_target after warmup."""
        if iteration <= self.warmup_iters:
            return 0.0
        progress = (iteration - self.warmup_iters) / (
            self.total_iters - self.warmup_iters
        )
        return self.lambda_target * min(progress, 1.0)

    def compute_ppa_loss(self, positions_tensor, iteration):
        """
        Compute surrogate PPA loss and gradient for macro positions.

        Args:
            positions_tensor: (N, 2) tensor of normalized macro centers.
            iteration: current DREAMPlace iteration number.

        Returns:
            (loss_value, gradient) or (0, None) if before warmup or skipped.
        """
        lam = self.get_lambda(iteration)
        if lam == 0.0:
            return 0.0, None

        if iteration % self.eval_every != 0:
            return 0.0, None

        pos = positions_tensor.detach().clone().requires_grad_(True)

        net_pin_positions = []
        for net in self.nets:
            idxs = [idx for idx, _, _ in net]
            dxs = torch.tensor([dx for _, dx, _ in net], device=self.device)
            dys = torch.tensor([dy for _, _, dy in net], device=self.device)
            pin_pos = torch.stack([pos[idxs, 0] + dxs, pos[idxs, 1] + dys], dim=1)
            net_pin_positions.append(pin_pos)

        spatial = self.diff_grid(pos, self.sizes_t, net_pin_positions)
        node_feat = self.diff_node(pos, self.sizes_t, self.nets,
                                   self.pin_counts, self.net_degrees)

        pred = self.model(
            node_feat.unsqueeze(0), self.edge_index, spatial.unsqueeze(0),
            self.edge_weight,
        )
        ppa_loss = pred[0, 0] + pred[0, 1]  # WNS + TNS
        ppa_loss.backward()

        return lam * ppa_loss.item(), lam * pos.grad
