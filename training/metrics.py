"""Segmentation metrics for semantic segmentation training."""

from typing import Dict, List
import torch


def compute_semseg_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    class_names: List[str],
    threshold: float = 0.5,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """Compute per-class IoU and Dice, plus mean metrics.

    Args:
        preds:       [B, K, H, W] sigmoid probs (K = C or C+1 incl. ignored)
        targets:     [B, C+1, H, W] one-hot (last channel = ignored mask)
        class_names: names for active classes (length C)
        threshold:   binarization threshold
        eps:         numerical stability epsilon

    Returns:
        Dict with keys: iou/{name}, dice/{name}, mIoU, mDice
    """
    n_active = targets.shape[1] - 1  # number of active classes
    valid_mask = 1.0 - targets[:, -1:, :, :]  # [B, 1, H, W]

    pred_bin = (preds[:, :n_active] > threshold).float() * valid_mask
    tgt_bin = targets[:, :n_active] * valid_mask

    # sum over (B, H, W) per channel → [C]
    dims = (0, 2, 3)
    tp = (pred_bin * tgt_bin).sum(dim=dims)
    fp = (pred_bin * (1.0 - tgt_bin)).sum(dim=dims)
    fn = ((1.0 - pred_bin) * tgt_bin).sum(dim=dims)

    iou = tp / (tp + fp + fn + eps)
    dice = 2.0 * tp / (2.0 * tp + fp + fn + eps)

    metrics: Dict[str, float] = {}
    for i, name in enumerate(class_names):
        metrics[f"iou/{name}"] = iou[i].item()
        metrics[f"dice/{name}"] = dice[i].item()

    metrics["mIoU"] = iou.mean().item()
    metrics["mDice"] = dice.mean().item()
    return metrics
