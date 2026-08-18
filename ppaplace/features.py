"""
Feature extraction for the PPA predictor.

Provides both NumPy (for data preprocessing) and differentiable PyTorch
(for gradient-guided placement) implementations of the 5-channel spatial
grid and 8-dimensional node feature vector.
"""

import numpy as np
import torch
import torch.nn.functional as F


MIXED_SIZE_SPATIAL_REPRESENTATION = 'complete_mixed_size_v1'
MIXED_SIZE_SPATIAL_CHANNELS = (
    'standard_cell_density',
    'full_net_pin_concentration',
    'macro_occupancy',
    'full_net_rudy',
    'full_net_bounding_box_density',
)


# ---------------------------------------------------------------------------
# NumPy implementations (used during data preprocessing and training)
# ---------------------------------------------------------------------------

def compute_spatial_grid(positions, sizes, nets, grid_size=64):
    """
    Compute 5-channel spatial grid from placement state.

    Channels:
        0: Cell density (overlap area per bin).
        1: Pin density (pin count per bin).
        2: Macro occupancy mask.
        3: RUDY congestion (1 / bbox_area distributed over bbox bins).
        4: Net bounding-box density (net BB overlap count per bin).

    Args:
        positions: (N, 2) normalized macro centers in [-1, 1].
        sizes: (N, 2) normalized macro sizes.
        nets: list of nets, each = [(macro_idx, dx, dy), ...].
        grid_size: spatial resolution.
    Returns:
        (5, grid_size, grid_size) float32 array, each channel in [0, 1].
    """
    N = positions.shape[0]
    grid = np.zeros((5, grid_size, grid_size), dtype=np.float32)
    half_w = sizes[:, 0] / 2
    half_h = sizes[:, 1] / 2

    edges = np.linspace(-1.0, 1.0, grid_size + 1)
    cell_w = 2.0 / grid_size
    cell_area = cell_w ** 2
    bin_left = edges[:-1]
    bin_right = edges[1:]

    # Ch 0: cell density
    for i in range(N):
        ox = np.maximum(0, np.minimum(positions[i, 0] + half_w[i], bin_right) -
                        np.maximum(positions[i, 0] - half_w[i], bin_left))
        oy = np.maximum(0, np.minimum(positions[i, 1] + half_h[i], bin_right) -
                        np.maximum(positions[i, 1] - half_h[i], bin_left))
        grid[0] += np.outer(oy, ox) / cell_area

    # Ch 2: macro occupancy mask
    for i in range(N):
        l = int(np.clip((positions[i, 0] - half_w[i] + 1) / 2.0 * grid_size, 0, grid_size - 1))
        r = int(np.clip((positions[i, 0] + half_w[i] + 1) / 2.0 * grid_size, 0, grid_size))
        b = int(np.clip((positions[i, 1] - half_h[i] + 1) / 2.0 * grid_size, 0, grid_size - 1))
        t = int(np.clip((positions[i, 1] + half_h[i] + 1) / 2.0 * grid_size, 0, grid_size))
        grid[2, b:t, l:r] = 1.0

    # Ch 1, 3, 4: pin density, RUDY, net BB density
    for net in nets:
        if len(net) < 2:
            continue
        xs = np.array([positions[idx, 0] + dx for idx, dx, dy in net])
        ys = np.array([positions[idx, 1] + dy for idx, dx, dy in net])

        gxs = np.clip(((xs + 1.0) / 2.0 * grid_size).astype(int), 0, grid_size - 1)
        gys = np.clip(((ys + 1.0) / 2.0 * grid_size).astype(int), 0, grid_size - 1)

        for gx, gy in zip(gxs, gys):
            grid[1, gy, gx] += 1.0

        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        bbox_w = x_max - x_min + 1e-6
        bbox_h = y_max - y_min + 1e-6
        demand = 1.0 / (bbox_w * bbox_h)

        gl = int(np.clip((x_min + 1) / 2.0 * grid_size, 0, grid_size - 1))
        gr = int(np.clip((x_max + 1) / 2.0 * grid_size, 0, grid_size))
        gb = int(np.clip((y_min + 1) / 2.0 * grid_size, 0, grid_size - 1))
        gt = int(np.clip((y_max + 1) / 2.0 * grid_size, 0, grid_size))

        grid[3, gb:gt, gl:gr] += demand
        grid[4, gb:gt, gl:gr] += 1.0

    # Normalize each channel to [0, 1]
    for c in range(5):
        cmax = grid[c].max()
        if cmax > 0:
            grid[c] /= cmax

    return grid


def _rasterize_rectangle_overlap(positions, sizes, grid_size):
    """Rasterize exact rectangle/bin overlap for an instance collection."""
    grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    if len(positions) == 0:
        return grid

    positions = np.asarray(positions, dtype=np.float64)
    sizes = np.asarray(sizes, dtype=np.float64)
    left = np.maximum(positions[:, 0] - sizes[:, 0] / 2.0, -1.0)
    right = np.minimum(positions[:, 0] + sizes[:, 0] / 2.0, 1.0)
    bottom = np.maximum(positions[:, 1] - sizes[:, 1] / 2.0, -1.0)
    top = np.minimum(positions[:, 1] + sizes[:, 1] / 2.0, 1.0)
    valid = (right > left) & (top > bottom)
    if not np.any(valid):
        return grid
    left, right = left[valid], right[valid]
    bottom, top = bottom[valid], top[valid]

    edges = np.linspace(-1.0, 1.0, grid_size + 1)
    cell_width = 2.0 / grid_size
    cell_area = cell_width ** 2
    left_bin = np.clip(
        np.floor((left + 1.0) / 2.0 * grid_size).astype(np.int64),
        0, grid_size - 1)
    right_bin = np.clip(
        np.floor(
            (np.nextafter(right, -np.inf) + 1.0)
            / 2.0 * grid_size).astype(np.int64),
        0, grid_size - 1)
    bottom_bin = np.clip(
        np.floor((bottom + 1.0) / 2.0 * grid_size).astype(np.int64),
        0, grid_size - 1)
    top_bin = np.clip(
        np.floor(
            (np.nextafter(top, -np.inf) + 1.0)
            / 2.0 * grid_size).astype(np.int64),
        0, grid_size - 1)

    # Standard cells are normally much smaller than one 64x64 bin. Handle
    # their at-most-2x2 overlaps as four vectorized scatter operations.
    compact = (
        (right_bin - left_bin <= 1)
        & (top_bin - bottom_bin <= 1))
    if np.any(compact):
        lx, rx = left_bin[compact], right_bin[compact]
        by, ty = bottom_bin[compact], top_bin[compact]
        l, r = left[compact], right[compact]
        b, t = bottom[compact], top[compact]
        overlap_left = np.minimum(r, edges[lx + 1]) - l
        overlap_right = np.where(
            rx == lx, 0.0, r - np.maximum(l, edges[rx]))
        overlap_bottom = np.minimum(t, edges[by + 1]) - b
        overlap_top = np.where(
            ty == by, 0.0, t - np.maximum(b, edges[ty]))
        np.add.at(
            grid, (by, lx),
            overlap_bottom * overlap_left / cell_area)
        np.add.at(
            grid, (by, rx),
            overlap_bottom * overlap_right / cell_area)
        np.add.at(
            grid, (ty, lx),
            overlap_top * overlap_left / cell_area)
        np.add.at(
            grid, (ty, rx),
            overlap_top * overlap_right / cell_area)

    # This fallback keeps the function exact for unusually large non-macro
    # cells without putting the common hundreds-of-thousands-cell path in a
    # Python loop.
    for row in np.flatnonzero(~compact):
        xs = np.arange(left_bin[row], right_bin[row] + 1)
        ys = np.arange(bottom_bin[row], top_bin[row] + 1)
        x_overlap = np.maximum(
            0.0,
            np.minimum(right[row], edges[xs + 1])
            - np.maximum(left[row], edges[xs]))
        y_overlap = np.maximum(
            0.0,
            np.minimum(top[row], edges[ys + 1])
            - np.maximum(bottom[row], edges[ys]))
        grid[np.ix_(ys, xs)] += (
            np.outer(y_overlap, x_overlap) / cell_area)
    return grid


def _rectangle_accumulate(
        x_min, x_max, y_min, y_max, weights, grid_size):
    """Accumulate weighted axis-aligned boxes with a 2D difference grid."""
    if len(weights) == 0:
        return np.zeros((grid_size, grid_size), dtype=np.float32)
    x_min = np.clip(np.asarray(x_min, dtype=np.float64), -1.0, 1.0)
    x_max = np.clip(np.asarray(x_max, dtype=np.float64), -1.0, 1.0)
    y_min = np.clip(np.asarray(y_min, dtype=np.float64), -1.0, 1.0)
    y_max = np.clip(np.asarray(y_max, dtype=np.float64), -1.0, 1.0)
    weights = np.asarray(weights, dtype=np.float64)
    valid = (x_max >= x_min) & (y_max >= y_min) & np.isfinite(weights)
    if not np.any(valid):
        return np.zeros((grid_size, grid_size), dtype=np.float32)
    x_min, x_max = x_min[valid], x_max[valid]
    y_min, y_max = y_min[valid], y_max[valid]
    weights = weights[valid]
    left = np.clip(
        np.floor((x_min + 1.0) / 2.0 * grid_size).astype(np.int64),
        0, grid_size - 1)
    right = np.clip(
        np.floor(
            (np.nextafter(x_max, -np.inf) + 1.0)
            / 2.0 * grid_size).astype(np.int64),
        0, grid_size - 1)
    bottom = np.clip(
        np.floor((y_min + 1.0) / 2.0 * grid_size).astype(np.int64),
        0, grid_size - 1)
    top = np.clip(
        np.floor(
            (np.nextafter(y_max, -np.inf) + 1.0)
            / 2.0 * grid_size).astype(np.int64),
        0, grid_size - 1)
    diff = np.zeros((grid_size + 1, grid_size + 1), dtype=np.float64)
    np.add.at(diff, (bottom, left), weights)
    np.add.at(diff, (top + 1, left), -weights)
    np.add.at(diff, (bottom, right + 1), -weights)
    np.add.at(diff, (top + 1, right + 1), weights)
    return np.cumsum(
        np.cumsum(diff, axis=0), axis=1)[:grid_size, :grid_size].astype(
            np.float32)


def compute_mixed_size_spatial_grid(placement, grid_size=64):
    """
    Compute the manuscript's five spatial channels from a complete DEF.

    Unlike ``compute_spatial_grid`` (the differentiable macro-only path),
    this production preprocessing function uses every standard-cell
    rectangle and every accepted full-net pin from the candidate placement.
    """
    component_positions = np.asarray(
        placement['component_positions'], dtype=np.float32)
    component_sizes = np.asarray(
        placement['component_sizes'], dtype=np.float32)
    macro_mask = np.asarray(
        placement['component_is_macro'], dtype=bool)
    pin_positions = np.asarray(
        placement['pin_positions'], dtype=np.float32)
    pin_net_ids = np.asarray(
        placement['pin_net_ids'], dtype=np.int32)
    net_count = int(placement['net_count'])

    if (
        component_positions.shape != component_sizes.shape
        or component_positions.ndim != 2
        or component_positions.shape[1] != 2
        or macro_mask.shape != (len(component_positions),)
        or pin_positions.shape != (len(pin_net_ids), 2)
        or net_count < 0
        or (len(pin_net_ids)
            and (pin_net_ids.min() < 0 or pin_net_ids.max() >= net_count))
    ):
        raise ValueError('Invalid mixed-size placement tensor shapes')
    if not (
        np.isfinite(component_positions).all()
        and np.isfinite(component_sizes).all()
        and np.isfinite(pin_positions).all()
        and np.all(component_sizes > 0)
    ):
        raise ValueError('Non-finite or nonpositive mixed-size placement')

    grid = np.zeros((5, grid_size, grid_size), dtype=np.float32)

    # Ch 0: exact standard-cell rectangle overlap divided by bin capacity.
    standard_mask = ~macro_mask
    grid[0] = _rasterize_rectangle_overlap(
        component_positions[standard_mask],
        component_sizes[standard_mask],
        grid_size)

    # Ch 2: discrete macro occupancy.
    macro_positions = component_positions[macro_mask]
    macro_sizes = component_sizes[macro_mask]
    for position, size in zip(macro_positions, macro_sizes):
        left = int(np.clip(
            np.floor(
                (position[0] - size[0] / 2.0 + 1.0)
                / 2.0 * grid_size),
            0, grid_size - 1))
        right = int(np.clip(
            np.floor(
                (np.nextafter(
                    position[0] + size[0] / 2.0, -np.inf) + 1.0)
                / 2.0 * grid_size),
            0, grid_size - 1))
        bottom = int(np.clip(
            np.floor(
                (position[1] - size[1] / 2.0 + 1.0)
                / 2.0 * grid_size),
            0, grid_size - 1))
        top = int(np.clip(
            np.floor(
                (np.nextafter(
                    position[1] + size[1] / 2.0, -np.inf) + 1.0)
                / 2.0 * grid_size),
            0, grid_size - 1))
        grid[2, bottom:top + 1, left:right + 1] = 1.0

    # Ch 1: full-net pin concentration.
    if len(pin_positions):
        pin_x = np.clip(
            np.floor(
                (pin_positions[:, 0] + 1.0)
                / 2.0 * grid_size).astype(np.int64),
            0, grid_size - 1)
        pin_y = np.clip(
            np.floor(
                (pin_positions[:, 1] + 1.0)
                / 2.0 * grid_size).astype(np.int64),
            0, grid_size - 1)
        np.add.at(grid[1], (pin_y, pin_x), 1.0)

    # Ch 3 and 4: full-net RUDY demand and bounding-box density.
    if net_count and len(pin_net_ids):
        counts = np.bincount(pin_net_ids, minlength=net_count)
        x_min = np.full(net_count, np.inf, dtype=np.float64)
        x_max = np.full(net_count, -np.inf, dtype=np.float64)
        y_min = np.full(net_count, np.inf, dtype=np.float64)
        y_max = np.full(net_count, -np.inf, dtype=np.float64)
        np.minimum.at(x_min, pin_net_ids, pin_positions[:, 0])
        np.maximum.at(x_max, pin_net_ids, pin_positions[:, 0])
        np.minimum.at(y_min, pin_net_ids, pin_positions[:, 1])
        np.maximum.at(y_max, pin_net_ids, pin_positions[:, 1])
        valid_nets = (
            (counts >= 2)
            & np.isfinite(x_min) & np.isfinite(x_max)
            & np.isfinite(y_min) & np.isfinite(y_max))
        x_min, x_max = x_min[valid_nets], x_max[valid_nets]
        y_min, y_max = y_min[valid_nets], y_max[valid_nets]
        widths = np.maximum(x_max - x_min, 1e-6)
        heights = np.maximum(y_max - y_min, 1e-6)
        grid[3] = _rectangle_accumulate(
            x_min, x_max, y_min, y_max,
            1.0 / (widths * heights), grid_size)
        grid[4] = _rectangle_accumulate(
            x_min, x_max, y_min, y_max,
            np.ones(len(x_min), dtype=np.float64), grid_size)

    for channel in range(5):
        # Difference-grid cancellation can leave sub-ulp negative residue.
        np.maximum(grid[channel], 0.0, out=grid[channel])
        maximum = float(grid[channel].max())
        if maximum > 0:
            grid[channel] /= maximum
        np.minimum(grid[channel], 1.0, out=grid[channel])
    return grid


def compute_node_features(positions, sizes, nets):
    """
    Compute per-node features for the GAT branch.

    Features: [x, y, w, h, aspect_ratio, pin_count, net_degree, avg_net_span].

    Args:
        positions: (N, 2) normalized macro centers in [-1, 1].
        sizes: (N, 2) normalized macro sizes.
        nets: list of nets, each = [(macro_idx, dx, dy), ...].
    Returns:
        (N, 8) float32 array.
    """
    N = positions.shape[0]
    features = np.zeros((N, 8), dtype=np.float32)

    features[:, 0] = positions[:, 0]
    features[:, 1] = positions[:, 1]
    features[:, 2] = sizes[:, 0]
    features[:, 3] = sizes[:, 1]
    features[:, 4] = sizes[:, 0] / (sizes[:, 1] + 1e-8)

    pin_count = np.zeros(N)
    net_degree = np.zeros(N)
    net_span_sum = np.zeros(N)
    net_span_count = np.zeros(N)

    for net in nets:
        seen = set()
        xs = []
        ys = []
        for idx, dx, dy in net:
            pin_count[idx] += 1
            xs.append(positions[idx, 0] + dx)
            ys.append(positions[idx, 1] + dy)
            if idx not in seen:
                net_degree[idx] += 1
                seen.add(idx)

        if len(net) >= 2:
            hpwl = (max(xs) - min(xs)) + (max(ys) - min(ys))
            for idx, _, _ in net:
                if idx in seen:
                    net_span_sum[idx] += hpwl
                    net_span_count[idx] += 1

    features[:, 5] = pin_count / max(pin_count.max(), 1)
    features[:, 6] = net_degree / max(net_degree.max(), 1)
    safe_count = np.maximum(net_span_count, 1)
    avg_span = np.where(net_span_count > 0, net_span_sum / safe_count, 0)
    features[:, 7] = avg_span / max(avg_span.max(), 1e-8)

    return features


# ---------------------------------------------------------------------------
# Differentiable PyTorch implementations (for gradient-guided placement)
# ---------------------------------------------------------------------------

class DiffSpatialGrid(torch.nn.Module):
    """
    Differentiable 5-channel spatial grid computation.

    Replaces discrete binning with continuous relaxations:
      - Ch 0 (cell density): clamp-based overlap (piecewise linear).
      - Ch 1 (pin density): Gaussian splatting.
      - Ch 2 (macro mask): sigmoid soft mask.
      - Ch 3 (RUDY): log-sum-exp smooth bounding box.
      - Ch 4 (net BB density): same Gaussian splatting as Ch 1.
    """

    def __init__(self, grid_size=64, sigma=1.5, gamma=10.0, sigmoid_k=20.0):
        super().__init__()
        self.grid_size = grid_size
        self.sigma = sigma
        self.gamma = gamma
        self.sigmoid_k = sigmoid_k

        edges = torch.linspace(-1.0, 1.0, grid_size + 1)
        self.register_buffer('bin_left', edges[:-1])
        self.register_buffer('bin_right', edges[1:])
        centers = (edges[:-1] + edges[1:]) / 2
        self.register_buffer('bin_cx', centers)
        self.register_buffer('bin_cy', centers)

        self.cell_w = 2.0 / grid_size
        self.cell_area = self.cell_w ** 2

    def forward(self, positions, sizes, net_pin_positions):
        """
        Args:
            positions: (N, 2) macro centers, requires_grad=True.
            sizes: (N, 2) macro sizes (constant).
            net_pin_positions: list of (K, 2) tensors, one per net.
        Returns:
            (5, G, G) spatial grid tensor.
        """
        G = self.grid_size
        device = positions.device
        N = positions.shape[0]

        half_w = sizes[:, 0] / 2
        half_h = sizes[:, 1] / 2

        # Accumulate contributions per channel (out-of-place for autograd).
        ch0_parts = []
        ch1_parts = []
        ch2_parts = []
        ch3_parts = []
        ch4_parts = []

        # Ch 0: cell density (clamp-based overlap, differentiable)
        for i in range(N):
            ox = torch.clamp(
                torch.minimum(positions[i, 0] + half_w[i], self.bin_right) -
                torch.maximum(positions[i, 0] - half_w[i], self.bin_left),
                min=0,
            )
            oy = torch.clamp(
                torch.minimum(positions[i, 1] + half_h[i], self.bin_right) -
                torch.maximum(positions[i, 1] - half_h[i], self.bin_left),
                min=0,
            )
            ch0_parts.append(torch.outer(oy, ox) / self.cell_area)

        # Ch 2: macro occupancy (sigmoid soft mask)
        for i in range(N):
            sx = (torch.sigmoid(self.sigmoid_k * (self.bin_cx - (positions[i, 0] - half_w[i]))) *
                  torch.sigmoid(self.sigmoid_k * ((positions[i, 0] + half_w[i]) - self.bin_cx)))
            sy = (torch.sigmoid(self.sigmoid_k * (self.bin_cy - (positions[i, 1] - half_h[i]))) *
                  torch.sigmoid(self.sigmoid_k * ((positions[i, 1] + half_h[i]) - self.bin_cy)))
            ch2_parts.append(torch.outer(sy, sx))

        # Ch 1, 3, 4: process nets
        for pin_pos in net_pin_positions:
            if pin_pos.shape[0] < 2:
                continue
            xs = pin_pos[:, 0]
            ys = pin_pos[:, 1]

            # Ch 1: pin density (Gaussian splatting)
            for k in range(pin_pos.shape[0]):
                wx = torch.exp(-((self.bin_cx - xs[k]) ** 2) / (2 * self.sigma ** 2 * self.cell_w ** 2))
                wy = torch.exp(-((self.bin_cy - ys[k]) ** 2) / (2 * self.sigma ** 2 * self.cell_w ** 2))
                ch1_parts.append(torch.outer(wy, wx))

            # Smooth bounding box via log-sum-exp
            x_max_s = (1 / self.gamma) * torch.logsumexp(self.gamma * xs, dim=0)
            x_min_s = -(1 / self.gamma) * torch.logsumexp(-self.gamma * xs, dim=0)
            y_max_s = (1 / self.gamma) * torch.logsumexp(self.gamma * ys, dim=0)
            y_min_s = -(1 / self.gamma) * torch.logsumexp(-self.gamma * ys, dim=0)

            bbox_w = x_max_s - x_min_s + 1e-6
            bbox_h = y_max_s - y_min_s + 1e-6

            # Ch 3: RUDY (sigmoid-weighted demand over bbox)
            demand = 1.0 / (bbox_w * bbox_h)
            wx = (torch.sigmoid(self.sigmoid_k * (self.bin_cx - x_min_s)) *
                  torch.sigmoid(self.sigmoid_k * (x_max_s - self.bin_cx)))
            wy = (torch.sigmoid(self.sigmoid_k * (self.bin_cy - y_min_s)) *
                  torch.sigmoid(self.sigmoid_k * (y_max_s - self.bin_cy)))
            bb = torch.outer(wy, wx)
            ch3_parts.append(demand * bb)

            # Ch 4: net BB density
            ch4_parts.append(bb)

        # Sum contributions per channel (out-of-place).
        def _sum_or_zero(parts):
            return torch.stack(parts).sum(dim=0) if parts else torch.zeros(G, G, device=device)

        grid = torch.stack([
            _sum_or_zero(ch0_parts),
            _sum_or_zero(ch1_parts),
            _sum_or_zero(ch2_parts),
            _sum_or_zero(ch3_parts),
            _sum_or_zero(ch4_parts),
        ])

        # Normalize each channel to [0, 1].
        eps = 1e-8
        maxvals = torch.amax(grid, dim=(1, 2), keepdim=True)
        grid = grid / (maxvals + eps)

        return grid


class DiffNodeFeatures(torch.nn.Module):
    """Differentiable node feature computation using log-sum-exp HPWL."""

    def __init__(self, gamma=10.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, positions, sizes, nets, pin_counts, net_degrees):
        """
        Args:
            positions: (N, 2) macro centers, requires_grad=True.
            sizes: (N, 2) macro sizes (constant).
            nets: list of nets, each = [(macro_idx, dx, dy), ...].
            pin_counts: (N,) pre-computed normalized pin counts.
            net_degrees: (N,) pre-computed normalized net degrees.
        Returns:
            (N, 8) node features.
        """
        N = positions.shape[0]
        device = positions.device
        features = torch.zeros(N, 8, device=device)

        features[:, 0] = positions[:, 0]
        features[:, 1] = positions[:, 1]
        features[:, 2] = sizes[:, 0]
        features[:, 3] = sizes[:, 1]
        features[:, 4] = sizes[:, 0] / (sizes[:, 1] + 1e-8)
        features[:, 5] = pin_counts
        features[:, 6] = net_degrees

        # Smooth avg net span via log-sum-exp HPWL
        span_sum = torch.zeros(N, device=device)
        span_count = torch.zeros(N, device=device)

        for net in nets:
            if len(net) < 2:
                continue
            idxs = [idx for idx, _, _ in net]
            dxs = torch.tensor([dx for _, dx, _ in net], device=device)
            dys = torch.tensor([dy for _, _, dy in net], device=device)

            xs = positions[idxs, 0] + dxs
            ys = positions[idxs, 1] + dys

            hpwl = ((1 / self.gamma) * (
                torch.logsumexp(self.gamma * xs, dim=0) +
                torch.logsumexp(-self.gamma * xs, dim=0) +
                torch.logsumexp(self.gamma * ys, dim=0) +
                torch.logsumexp(-self.gamma * ys, dim=0)
            ))

            seen = set()
            for idx, _, _ in net:
                if idx not in seen:
                    span_sum[idx] = span_sum[idx] + hpwl
                    span_count[idx] = span_count[idx] + 1
                    seen.add(idx)

        avg_span = torch.where(span_count > 0, span_sum / span_count, torch.zeros_like(span_sum))
        features[:, 7] = avg_span / (torch.amax(avg_span) + 1e-8)

        return features
