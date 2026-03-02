"""Loss functions for semantic segmentation training."""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig


def _split_active(
    pred: torch.Tensor, target: torch.Tensor
) -> tuple:
    """Return valid_mask, pred_active, target_active.

    Handles two conventions:
    - pred has C channels, target has C+1 (target includes ignored channel
      that pred doesn't)
    - pred has C+1 channels, target has C+1 (pred also has ignored channel)

    In both cases only the first C active class channels are compared.

    Args:
        pred:   [B, K, H, W] sigmoid probabilities (K = C or C+1)
        target: [B, C+1, H, W] one-hot, last channel = ignored mask

    Returns:
        valid_mask:    [B, 1, H, W]
        pred_active:   [B, C, H, W] masked
        target_active: [B, C, H, W] masked
    """
    n_active = target.shape[1] - 1  # number of active classes (excl. ignored)
    valid_mask = 1.0 - target[:, -1:, :, :]  # [B, 1, H, W]
    pred_active = pred[:, :n_active] * valid_mask
    target_active = target[:, :n_active] * valid_mask
    return valid_mask, pred_active, target_active


class MaskedBCELoss(nn.Module):
    """BCE loss that ignores pixels marked by the last (ignored) channel."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred:   [B, K, H, W] sigmoid probabilities
            target: [B, C+1, H, W] one-hot, last channel = ignored mask
        Returns:
            Scalar loss.
        """
        valid_mask, pred_active, target_active = _split_active(pred, target)

        loss = F.binary_cross_entropy(
            pred_active, target_active, reduction="sum"
        )
        valid_count = valid_mask.sum() * pred_active.shape[1]
        return loss / (valid_count + self.eps)


class TverskyLoss(nn.Module):
    """Tversky loss with per-channel computation over valid pixels."""

    def __init__(
        self, alpha: float = 0.3, beta: float = 0.7, eps: float = 1e-6
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred:   [B, K, H, W] sigmoid probabilities
            target: [B, C+1, H, W] one-hot, last channel = ignored mask
        Returns:
            Scalar loss.
        """
        _, pred_active, target_active = _split_active(pred, target)

        # sum over (B, H, W) per channel
        dims = (0, 2, 3)
        tp = (pred_active * target_active).sum(dim=dims)
        fp = (pred_active * (1.0 - target_active)).sum(dim=dims)
        fn = ((1.0 - pred_active) * target_active).sum(dim=dims)

        tversky_index = tp / (
            tp + self.alpha * fp + self.beta * fn + self.eps
        )
        return 1.0 - tversky_index.mean()


class FocalLoss(nn.Module):
    """Focal loss with masked ignored pixels."""

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred:   [B, K, H, W] sigmoid probabilities
            target: [B, C+1, H, W] one-hot, last channel = ignored mask
        Returns:
            Scalar loss.
        """
        valid_mask, pred_active, target_active = _split_active(pred, target)

        bce = F.binary_cross_entropy(
            pred_active, target_active, reduction="none"
        )
        pt = torch.exp(-bce)
        focal = self.alpha * (1.0 - pt) ** self.gamma * bce

        valid_count = valid_mask.sum() * pred_active.shape[1]
        return focal.sum() / (valid_count + self.eps)


class SegmentationLoss(nn.Module):
    """Weighted combination of segmentation losses from config."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        trevsky_cfg = cfg.criterion_params.trevsky
        self.bce_loss = MaskedBCELoss()
        self.tversky_loss = TverskyLoss(
            alpha=trevsky_cfg.alpha, beta=trevsky_cfg.beta
        )
        self.focal_loss = FocalLoss()

        # weights from config
        metrics = cfg.callbacks_params.loss_aggregator.metrics
        self.w_bce = float(metrics.get("loss_bce", 0.0))
        self.w_tversky = float(metrics.get("loss_trevsky", 0.0))
        self.w_focal = float(metrics.get("loss_focal", 0.0))

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            pred:   [B, K, H, W] sigmoid probabilities
            target: [B, C+1, H, W] one-hot, last channel = ignored mask
        Returns:
            Dict with keys: loss, loss_bce, loss_tversky[, loss_focal]
        """
        out: Dict[str, torch.Tensor] = {}

        loss_bce = self.bce_loss(pred, target)
        loss_tversky = self.tversky_loss(pred, target)
        loss_focal = self.focal_loss(pred, target)

        out["loss_bce"] = loss_bce
        out["loss_tversky"] = loss_tversky

        total = self.w_bce * loss_bce + self.w_tversky * loss_tversky
        if self.w_focal > 0.0:
            out["loss_focal"] = loss_focal
            total = total + self.w_focal * loss_focal

        out["loss"] = total
        return out
