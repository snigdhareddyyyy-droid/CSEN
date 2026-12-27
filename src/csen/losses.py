"""Training objective for support estimation."""

import torch
from torch.nn import functional as F


def soft_f1_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """1 - F1 computed on probabilities, averaged over the batch."""
    pred, target = pred.flatten(1), target.flatten(1)
    tp = (pred * target).sum(dim=1)
    # 2TP + FP + FN is the same as sum(pred) + sum(target).
    return (1 - (2 * tp + eps) / (pred.sum(dim=1) + target.sum(dim=1) + eps)).mean()


def support_loss(pred: torch.Tensor, target: torch.Tensor, f1_weight: float) -> torch.Tensor:
    return F.mse_loss(pred, target) + f1_weight * soft_f1_loss(pred, target)
