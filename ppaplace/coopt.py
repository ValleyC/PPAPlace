"""Shared-feature timing co-objective for DREAMPlace integration."""

import torch
from .checkpoint import require_cost_model
from .representation import FEATURE_VERSION, PlacementFeatures


class PPACoObjective:
    def __init__(self, model, circuit_data, device='cuda', warmup_iters=200,
                 total_iters=1000, lambda_target=0.01, eval_every=10,
                 placement_state=None):
        require_cost_model(model)
        if getattr(model, 'feature_version', None) != FEATURE_VERSION:
            raise ValueError('CoOpt requires a shared mixed-size feature checkpoint')
        if placement_state is None:
            raise ValueError('CoOpt requires the complete initial placement state')
        if total_iters <= warmup_iters or eval_every < 1 or lambda_target < 0:
            raise ValueError('Invalid co-optimization schedule')
        self.model = model.eval()
        self.features = PlacementFeatures(placement_state, circuit_data,
                            **getattr(model, 'feature_config', {})).to(device)
        self.edges = torch.as_tensor(circuit_data['edge_index'], dtype=torch.long, device=device)
        self.weights = torch.as_tensor(circuit_data['edge_weights'], dtype=torch.float32, device=device)
        self.warmup_iters, self.total_iters = warmup_iters, total_iters
        self.lambda_target, self.eval_every = lambda_target, eval_every

    def get_lambda(self, iteration):
        progress = (iteration - self.warmup_iters) / (self.total_iters - self.warmup_iters)
        return self.lambda_target * min(max(progress, 0.), 1.)

    def compute_ppa_loss(self, positions_tensor, iteration, component_positions=None):
        """Return a gradient with respect to the supplied coordinates.

        Pass current complete component_positions to refresh standard-cell and
        full-net features as the analytical placer moves them. Without it this
        optimizes macros with the input standard cells held constant.
        """
        weight = self.get_lambda(iteration)
        if weight == 0 or iteration % self.eval_every:
            return 0., None
        if component_positions is not None:
            position = component_positions.detach().clone().requires_grad_(True)
            node, grid = self.features(component_positions=position)
        else:
            position = positions_tensor.detach().clone().requires_grad_(True)
            node, grid = self.features(macro_positions=position)
        prediction = self.model(node, self.edges, grid, self.weights)
        loss = prediction[0] + prediction[1]
        gradient, = torch.autograd.grad(loss, position)
        if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
            raise FloatingPointError('Non-finite co-optimization objective/gradient')
        return weight * float(loss.detach()), weight * gradient
