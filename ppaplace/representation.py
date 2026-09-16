"""Shared, differentiable features over complete mixed-size placements.

Preprocessing calls this module under no_grad; refinement calls the very same
forward function with candidate coordinates requiring gradients. Large pin and
cell collections are accumulated in chunks, without a pins x H x W tensor.
"""

import numpy as np
import torch
from torch import nn

FEATURE_VERSION = 'smooth_complete_mixed_size_v2'


def segment_logsumexp(values, ids, count):
    maxima = values.new_full((count, values.shape[1]), -torch.inf)
    indices = ids[:, None].expand_as(values)
    maxima.scatter_reduce_(0, indices, values.detach(), reduce='amax')
    sums = values.new_zeros(maxima.shape)
    sums.scatter_add_(0, indices, torch.exp(values - maxima[ids]))
    return maxima + sums.clamp_min(torch.finfo(values.dtype).tiny).log()


class PlacementFeatures(nn.Module):
    def __init__(self, placement, circuit_data, grid_size=64, sigma=1.5,
                 gamma=10.0, sigmoid_k=20.0, chunk_size=4096):
        super().__init__()
        self.config = dict(grid_size=grid_size, sigma=sigma, gamma=gamma,
                           sigmoid_k=sigmoid_k, chunk_size=chunk_size)
        self.grid_size = grid_size
        self.sigma, self.gamma, self.sigmoid_k = sigma, gamma, sigmoid_k
        self.chunk_size = chunk_size
        self.net_count = int(placement['net_count'])

        def buffer(name, value, dtype=torch.float32):
            self.register_buffer(name, torch.as_tensor(np.array(value, copy=True), dtype=dtype))

        buffer('base_positions', placement['component_positions'])
        buffer('sizes', placement['component_sizes'])
        buffer('macro_mask', placement['component_is_macro'], torch.bool)
        buffer('macro_indices', circuit_data['_macro_component_indices'], torch.long)
        buffer('base_pins', placement['pin_positions'])
        buffer('pin_owners', circuit_data['_full_net_pin_component_indices'], torch.long)
        buffer('net_ids', placement['pin_net_ids'], torch.long)
        edges = torch.linspace(-1., 1., grid_size + 1)
        self.register_buffer('left', edges[:-1])
        self.register_buffer('right', edges[1:])
        self.register_buffer('centers', (edges[:-1] + edges[1:]) / 2)
        # Macro degree/span use all incident nets, including standard-cell pins.
        reverse = np.full(len(placement['component_positions']), -1, dtype=np.int64)
        reverse[np.asarray(circuit_data['_macro_component_indices'])] = np.arange(len(self.macro_indices))
        owners = np.asarray(circuit_data['_full_net_pin_component_indices'])
        macro_owner = np.where(owners >= 0, reverse[np.maximum(owners, 0)], -1)
        valid = macro_owner >= 0
        pairs = np.unique(np.stack([macro_owner[valid], np.asarray(placement['pin_net_ids'])[valid]], axis=1), axis=0)
        buffer('incident_macros', pairs[:, 0], torch.long)
        buffer('incident_nets', pairs[:, 1], torch.long)
        pins = np.bincount(macro_owner[valid], minlength=len(self.macro_indices))
        degrees = np.bincount(pairs[:, 0], minlength=len(self.macro_indices))
        buffer('pin_counts', pins / max(pins.max(initial=0), 1))
        buffer('net_degrees', degrees / max(degrees.max(initial=0), 1))
        buffer('degree_counts', np.maximum(degrees, 1))

    def _accumulate(self, n, function):
        out = self.base_positions.new_zeros((self.grid_size, self.grid_size))
        for start in range(0, n, self.chunk_size):
            sx, sy, weights = function(slice(start, start + self.chunk_size))
            out = out + (sy * weights[:, None]).T @ sx
        return out

    def forward(self, macro_positions=None, component_positions=None):
        if macro_positions is not None and component_positions is not None:
            raise ValueError('Specify macro or complete component coordinates, not both')
        positions = self.base_positions
        if component_positions is not None:
            positions = component_positions
        elif macro_positions is not None:
            positions = positions.index_copy(0, self.macro_indices, macro_positions)
        if positions.shape != self.base_positions.shape:
            raise ValueError('Complete component coordinate shape mismatch')
        pin_delta = (positions - self.base_positions)[self.pin_owners.clamp_min(0)]
        pins = self.base_pins + pin_delta * (self.pin_owners >= 0)[:, None]
        cell_width = 2. / self.grid_size
        standard = ~self.macro_mask
        cell_pos, cell_sizes = positions[standard], self.sizes[standard]

        def cell_overlap(s):
            lo, hi = cell_pos[s] - cell_sizes[s] / 2, cell_pos[s] + cell_sizes[s] / 2
            ox = (torch.minimum(hi[:, 0, None], self.right) - torch.maximum(lo[:, 0, None], self.left)).clamp_min(0)
            oy = (torch.minimum(hi[:, 1, None], self.right) - torch.maximum(lo[:, 1, None], self.left)).clamp_min(0)
            return ox, oy, ox.new_full((len(ox),), 1. / cell_width**2)

        density = self._accumulate(len(cell_pos), cell_overlap)

        def gaussian(s):
            d = pins[s, :, None] - self.centers
            w = torch.exp(-d.square() / (2 * (self.sigma * cell_width)**2))
            return w[:, 0], w[:, 1], w.new_ones(len(w))

        pin_density = self._accumulate(len(pins), gaussian)

        def boxes(lo, hi, weights):
            def chunk(s):
                w = (torch.sigmoid(self.sigmoid_k * (self.centers - lo[s, :, None]))
                     * torch.sigmoid(self.sigmoid_k * (hi[s, :, None] - self.centers)))
                return w[:, 0], w[:, 1], weights[s]
            return self._accumulate(len(lo), chunk)

        macro_pos, macro_sizes = positions[self.macro_indices], self.sizes[self.macro_indices]
        occupancy = boxes(macro_pos - macro_sizes / 2, macro_pos + macro_sizes / 2,
                          positions.new_ones(len(macro_pos)))
        if len(pins):
            high = segment_logsumexp(self.gamma * pins, self.net_ids, self.net_count) / self.gamma
            low = -segment_logsumexp(-self.gamma * pins, self.net_ids, self.net_count) / self.gamma
            span = (high - low).clamp_min(1e-6)
            demand = 1. / span.prod(dim=1)
            rudy = boxes(low, high, demand)
            bbox_density = boxes(low, high, torch.ones_like(demand))
            span_sum = positions.new_zeros(len(macro_pos)).scatter_add(
                0, self.incident_macros, span.sum(dim=1)[self.incident_nets])
            avg_span = span_sum / self.degree_counts
        else:
            rudy = bbox_density = density * 0
            avg_span = positions.new_zeros(len(macro_pos))
        node = torch.cat([
            macro_pos, macro_sizes,
            (macro_sizes[:, 0] / macro_sizes[:, 1].clamp_min(1e-8))[:, None],
            self.pin_counts[:, None], self.net_degrees[:, None],
            (avg_span / avg_span.amax().clamp_min(1e-8))[:, None],
        ], dim=1)
        grid = torch.stack([density, pin_density, occupancy, rudy, bbox_density])
        grid = grid / grid.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        return node, grid


def extract_features(placement, circuit_data, device='cpu', **kwargs):
    """Training preprocessing uses the same forward path as optimization."""
    with torch.no_grad():
        nf, grid = PlacementFeatures(placement, circuit_data, **kwargs).to(device)()
    return nf.cpu().numpy(), grid.cpu().numpy()
