"""Composite BCE + Focal Loss for imbalanced deepfake classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Numerically stable binary Focal Loss operating on raw logits.

    Paper Eq. (12):
        L_Focal = -mean(alpha_t * (1 - p_t)^gamma * log(p_t))
    where alpha_t = alpha for y=1 and (1 - alpha) for y=0.
    """

    def __init__(self, alpha: float = 0.5, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.view_as(logits).float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * torch.pow((1.0 - p_t).clamp(min=1e-6), self.gamma)
        return (focal_weight * bce).mean()


class CompositeDeepfakeLoss(nn.Module):
    """Composite loss: 0.6 * BCE + 0.4 * Focal Loss (Paper Eq. 13)."""

    def __init__(
        self,
        bce_weight: float = 0.6,
        focal_weight: float = 0.4,
        focal_alpha: float = 0.5,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.focal_weight = focal_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.view_as(logits).float()
        return self.bce_weight * self.bce(logits, targets) + self.focal_weight * self.focal(logits, targets)
