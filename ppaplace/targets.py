"""One target convention for training, ranking, and placement optimization."""

import numpy as np
import torch
from scipy import stats

TARGET_NAMES = ('WNS', 'TNS', 'Power', 'Area')
TARGET_CONVENTION = 'lower_is_better_v1'
TARGET_SIGNS = (-1.0, -1.0, 1.0, 1.0)


def to_costs(targets):
    """Negate WNS/TNS: improving negative slack must decrease the cost."""
    if isinstance(targets, torch.Tensor):
        return targets * targets.new_tensor(TARGET_SIGNS)
    return np.asarray(targets) * np.asarray(TARGET_SIGNS)


def fit_normalization(raw_targets):
    """Fit on training labels only, in float64, including constant columns."""
    costs = to_costs(raw_targets.to(torch.float64))
    if costs.ndim != 2 or costs.shape[1] != 4 or not len(costs):
        raise ValueError('Expected nonempty N x 4 raw targets')
    if not torch.isfinite(costs).all():
        raise ValueError('Non-finite PPA labels')
    # Center before reduction to avoid losing small differences at large offsets.
    origin = costs[0]
    delta = costs - origin
    mean = origin + delta.mean(dim=0)
    std = delta.std(dim=0, unbiased=False)
    constant = (costs.amax(dim=0) == costs.amin(dim=0))
    std = torch.where(constant, torch.ones_like(std), std)
    return mean, std


def normalize_targets(raw_targets, mean, std):
    return ((to_costs(raw_targets.to(torch.float64)) - mean.to(torch.float64))
            / std.to(torch.float64)).to(torch.float32)


def normal_rank_targets(raw_training_targets):
    """Training-only normal-score costs, robust to extreme label magnitudes.

    Fit each column's empirical midranks on this circuit's TRAINING labels only.
    Ties receive equal scores and constant columns become exactly zero. These
    scores encode order, not recoverable physical timing units.
    """
    costs = to_costs(raw_training_targets.to(torch.float64))
    if costs.ndim != 2 or costs.shape[1] != 4 or not len(costs) or not torch.isfinite(costs).all():
        raise ValueError('Expected finite, nonempty N x 4 training targets')
    result = torch.empty_like(costs)
    for col in range(costs.shape[1]):
        _, inverse, counts = torch.unique(costs[:, col], sorted=True,
                                          return_inverse=True, return_counts=True)
        counts = counts.to(torch.float64)
        probability = (counts.cumsum(0) - counts / 2) / len(costs)
        scores = 2.**.5 * torch.erfinv(2 * probability - 1)
        result[:, col] = scores[inverse]
    return result.to(torch.float32)


def ranking_metrics(raw_targets, predicted_costs, top_k=5):
    """Rank in cost space; selected timing labels remain in original units."""
    raw = np.asarray(raw_targets, dtype=np.float64)
    pred = np.asarray(predicted_costs, dtype=np.float64)
    if raw.shape != pred.shape or raw.ndim != 2 or raw.shape[1] != 4:
        raise ValueError('Targets and predictions must both have shape N x 4')
    if not len(raw) or not np.isfinite(raw).all() or not np.isfinite(pred).all():
        raise ValueError('Cannot evaluate empty or non-finite predictions/targets')
    costs = to_costs(raw)
    k = min(int(top_k), len(raw))
    if k < 1:
        raise ValueError('top_k must be positive')
    result = {}
    for col, name in enumerate(TARGET_NAMES):
        y, p = costs[:, col], pred[:, col]
        variable = np.ptp(y) > 0
        pred_variable = np.ptp(p) > 0
        selected = np.argsort(p, kind='stable')[:k]
        oracle = np.argsort(y, kind='stable')[:k]
        result[name] = {
            'count': len(y), 'constant_target': not variable,
            'kendall_tau': float(stats.kendalltau(y, p).statistic)
                if variable and pred_variable else None,
            'spearman_rho': float(stats.spearmanr(y, p).statistic)
                if variable and pred_variable else None,
            'top5_acc': len(set(selected) & set(oracle)) / k if variable else None,
            'top_k': k,
            'selected_indices': selected.tolist(),
            'selected_mean_raw': float(raw[selected, col].mean()),
            'population_mean_raw': float(raw[:, col].mean()),
            'oracle_mean_raw': float(raw[oracle, col].mean()),
            'selected_regret': float((y[selected].mean() - y[oracle].mean())
                                     / np.ptp(y)) if variable else 0.0,
        }
    return result
