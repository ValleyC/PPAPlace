"""MSE + pairwise ranking loss (Equations 5-6 in the paper)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PPALoss(nn.Module):
    """Composite loss: MSE for regression + hinge-based pairwise ranking."""

    def __init__(self, lambda_rank=0.1, ranking='hinge'):
        super().__init__()
        if ranking not in ('hinge', 'logistic'):
            raise ValueError('Unknown ranking loss')
        self.lambda_rank = lambda_rank
        self.ranking = ranking

    def forward(self, pred, target):
        """
        Args:
            pred: (B, K) predicted PPA values.
            target: (B, K) ground-truth PPA values (z-score normalized).
        Returns:
            (total_loss, mse_loss, rank_loss).
        """
        mse = F.mse_loss(pred, target)

        B = pred.size(0)
        if B < 2:
            return mse, mse, torch.tensor(0.0, device=pred.device)

        diff_true = target.unsqueeze(1) - target.unsqueeze(0)  # (B, B, K)
        diff_pred = pred.unsqueeze(1) - pred.unsqueeze(0)

        mask = torch.triu(torch.ones(B, B, device=pred.device), diagonal=1)
        if self.ranking == 'logistic':
            # Bounded weights keep a rare extreme slack from dominating all
            # comparisons. Unlike the zero-margin hinge, tied predictions on
            # unequal targets have a useful ordering gradient.
            weights = diff_true.abs().clamp(max=1.0) * mask.unsqueeze(-1)
            violations = F.softplus(-diff_true.sign() * diff_pred)
            rank_loss = (weights * violations).sum() / weights.sum().clamp_min(1.)
        else:
            violations = F.relu(-diff_true * diff_pred)
            rank_loss = (violations * mask.unsqueeze(-1)).sum() / (
                mask.sum() * pred.size(1)
            )

        loss = mse + self.lambda_rank * rank_loss
        return loss, mse, rank_loss
