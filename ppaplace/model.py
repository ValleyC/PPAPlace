"""Dual-stream PPA predictor: GAT + CNN -> MLP."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    """Multi-head graph attention layer (pure PyTorch, no torch_geometric)."""

    def __init__(self, in_dim, out_dim, n_heads=4, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = out_dim // n_heads
        assert out_dim % n_heads == 0

        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        nn.init.xavier_uniform_(self.a_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.a_dst.unsqueeze(0))

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, h, edge_index, edge_weight=None):
        """
        Args:
            h: (N, in_dim) node features.
            edge_index: (2, E) source -> target edges.
            edge_weight: (E,) optional edge weights (e.g. shared net count).
        Returns:
            (N, out_dim) updated features.
        """
        N = h.size(0)
        h_proj = self.W(h)
        h_heads = h_proj.view(N, self.n_heads, self.head_dim)

        src, dst = edge_index

        e_src = (h_heads[src] * self.a_src).sum(dim=-1)
        e_dst = (h_heads[dst] * self.a_dst).sum(dim=-1)
        e = self.leaky_relu(e_src + e_dst)

        # Scale attention logits by edge weight (number of shared nets).
        if edge_weight is not None:
            e = e + edge_weight.unsqueeze(-1).log()

        e_max = torch.zeros(N, self.n_heads, device=h.device)
        e_max.scatter_reduce_(
            0, dst.unsqueeze(1).expand_as(e), e,
            reduce='amax', include_self=True,
        )
        e_norm = torch.exp(e - e_max[dst])

        e_sum = torch.zeros(N, self.n_heads, device=h.device)
        e_sum.scatter_add_(0, dst.unsqueeze(1).expand_as(e_norm), e_norm)
        alpha = e_norm / (e_sum[dst] + 1e-8)
        alpha = self.dropout(alpha)

        msg = h_heads[src] * alpha.unsqueeze(-1)
        out = torch.zeros(N, self.n_heads, self.head_dim, device=h.device)
        out.scatter_add_(0, dst.unsqueeze(1).unsqueeze(2).expand_as(msg), msg)

        out = out.view(N, -1)
        out = self.norm(out + h_proj)
        return out


class PPAPredictor(nn.Module):
    """
    Dual-stream PPA predictor.

    GAT branch: 4-layer GAT on netlist graph -> readout -> e_g (256).
    CNN branch: 3 stride-2 convolutions on a spatial grid -> readout -> e_s (256).
    MLP head: [e_g; e_s] (512) -> 256 -> 4 normalized costs.
    New checkpoints use [-WNS, -TNS, Power, Area]; legacy checkpoint loading
    explicitly restores the old stride and raw-target conventions.
    """

    def __init__(self, node_feat_dim=8, grid_channels=5, hidden_dim=128,
                 n_heads=4, n_gat_layers=4, embed_dim=256, dropout=0.1,
                 cnn_downsample=True, readout='mean'):
        super().__init__()
        if readout not in ('mean', 'mean_max'):
            raise ValueError(f'Unknown readout: {readout}')
        self.readout = readout
        self.model_config = dict(node_feat_dim=node_feat_dim,
            grid_channels=grid_channels, hidden_dim=hidden_dim, n_heads=n_heads,
            n_gat_layers=n_gat_layers, embed_dim=embed_dim, dropout=dropout,
            cnn_downsample=cnn_downsample, readout=readout)
        readout_multiplier = 2 if readout == 'mean_max' else 1

        # GAT branch
        self.node_encoder = nn.Sequential(
            nn.Linear(node_feat_dim, hidden_dim),
            nn.ReLU(),
        )
        self.gat_layers = nn.ModuleList([
            GATLayer(hidden_dim, hidden_dim, n_heads=n_heads, dropout=dropout)
            for _ in range(n_gat_layers)
        ])
        self.gat_act = nn.ReLU()
        self.graph_proj = nn.Linear(hidden_dim * readout_multiplier, embed_dim)

        # CNN branch
        self.cnn = nn.Sequential(
            nn.Conv2d(grid_channels, 32, 3, stride=2 if cnn_downsample else 1, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2 if cnn_downsample else 1, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2 if cnn_downsample else 1, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.spatial_proj = nn.Linear(128 * readout_multiplier, embed_dim)

        # MLP head
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 4),
        )

    def forward(self, node_features, edge_index, spatial_grid, edge_weight=None):
        """
        Args:
            node_features: (B, N, 8) or (N, 8).
            edge_index: (2, E).
            spatial_grid: (B, 5, 64, 64) or (5, 64, 64).
            edge_weight: (E,) optional edge weights.
        Returns:
            (B, 4) predictions in the checkpoint's target convention.
        """
        single = node_features.dim() == 2
        if single:
            node_features = node_features.unsqueeze(0)
            spatial_grid = spatial_grid.unsqueeze(0)

        B, N, D = node_features.shape

        # Disjoint graph batching is equivalent to the per-sample GAT loop.
        offsets = torch.arange(B, device=edge_index.device) * N
        batched_edges = (edge_index[:, None, :] + offsets[None, :, None]).reshape(2, -1)
        batched_weights = edge_weight.repeat(B) if edge_weight is not None else None
        h = self.node_encoder(node_features.reshape(B * N, D))
        for gat in self.gat_layers:
            h = self.gat_act(gat(h, batched_edges, batched_weights))
        h = h.reshape(B, N, -1)
        if self.readout == 'mean_max':
            # Keep localized responses alongside the global average. This is an
            # opt-in trained architecture, not a change to existing checkpoints.
            e_g = self.graph_proj(torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1))
            spatial = self.cnn[:-1](spatial_grid)
            e_s = torch.cat([spatial.mean(dim=(2, 3)), spatial.amax(dim=(2, 3))], dim=1)
        else:
            e_g = self.graph_proj(h.mean(dim=1))
            e_s = self.cnn(spatial_grid).view(B, -1)
        e_s = self.spatial_proj(e_s)

        out = self.mlp(torch.cat([e_g, e_s], dim=1))

        if single:
            out = out.squeeze(0)
        return out
