"""Standalone evaluation script for grassland semantic segmentation.

Loads a pretrained checkpoint, runs inference over a dataset split,
and reports per-class IoU/Dice, mIoU, mDice, and losses.

Usage:
    python eval_semseg.py --checkpoint path/to/best.ckpt
    python eval_semseg.py --checkpoint path/to/best.ckpt --split valid
    python eval_semseg.py --checkpoint path/to/best.ckpt --split test \\
        --config exp_outdoor_semseg00 --batch-size 8 --output metrics.json
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from omegaconf import DictConfig

from dataset.base_dataloader import IDataLoader
from ml.registry import MODELS
from models.model_utils import get_model
from training.losses import SegmentationLoss
from training.metrics import compute_semseg_metrics
from utils.config_utils import parse_experiment_config

CLASS_NAMES: List[str] = ["background", "grass", "vegetation"]


def load_checkpoint(
    model: torch.nn.Module, ckpt_path: str, device: str
) -> Dict:
    """Load model weights from a checkpoint file.

    Handles two formats:
    - PyTorch Lightning .ckpt: state_dict with 'model.' prefix
    - Legacy .pth: model_state_dict key

    Returns the raw checkpoint dict (for metadata access).
    """
    ckpt = torch.load(ckpt_path, map_location=device)

    if "state_dict" in ckpt:
        # Lightning checkpoint: strip 'model.' prefix added by LightningModule
        raw = ckpt["state_dict"]
        state_dict = {
            k[len("model."):]: v
            for k, v in raw.items()
            if k.startswith("model.")
        }
    elif "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        raise ValueError(
            f"Unrecognized checkpoint format. Keys found: {list(ckpt.keys())}"
        )

    model.load_state_dict(state_dict)
    return ckpt


def run_eval(
    cfg: DictConfig,
    ckpt_path: str,
    split: str,
    device: str,
) -> Dict[str, float]:
    """Run full evaluation loop and return metrics dict."""

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = get_model(cfg, MODELS, mode="eval")
    model.to(device)
    ckpt_meta = load_checkpoint(model, ckpt_path, device)
    model.eval()

    ckpt_epoch = ckpt_meta.get("epoch", "?")
    print(f"Loaded checkpoint: {ckpt_path}  (epoch {ckpt_epoch})")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    loader = IDataLoader(cfg).get_loaders((split,))[split]
    n_samples = len(loader.dataset)  # type: ignore[arg-type]
    n_batches = len(loader)
    print(f"Split '{split}': {n_samples} samples, {n_batches} batches")

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    criterion = SegmentationLoss(cfg)

    # ------------------------------------------------------------------
    # Evaluation loop
    # ------------------------------------------------------------------
    all_preds: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    sum_loss = 0.0
    sum_loss_bce = 0.0
    sum_loss_tversky = 0.0

    with torch.no_grad():
        for i, batch in enumerate(loader):
            images = batch["image"].to(device)
            targets = batch["semseg"].to(device)

            preds = model(images)
            losses = criterion(preds, targets)

            sum_loss += losses["loss"].item()
            sum_loss_bce += losses["loss_bce"].item()
            sum_loss_tversky += losses["loss_tversky"].item()

            all_preds.append(preds.detach().cpu())
            all_targets.append(targets.detach().cpu())

            if (i + 1) % 10 == 0 or (i + 1) == n_batches:
                print(f"  batch {i + 1}/{n_batches}", end="\r")

    print()  # newline after progress

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    preds_all = torch.cat(all_preds, dim=0)
    targets_all = torch.cat(all_targets, dim=0)

    metrics = compute_semseg_metrics(preds_all, targets_all, CLASS_NAMES)
    metrics["loss"] = sum_loss / n_batches
    metrics["loss_bce"] = sum_loss_bce / n_batches
    metrics["loss_tversky"] = sum_loss_tversky / n_batches

    return metrics


def print_metrics(metrics: Dict[str, float], split: str) -> None:
    iou_keys = sorted(k for k in metrics if k.startswith("iou/"))
    dice_keys = sorted(k for k in metrics if k.startswith("dice/"))
    loss_keys = ["loss", "loss_bce", "loss_tversky"]
    summary_keys = ["mIoU", "mDice"]

    sep = "=" * 48
    print(f"\n{sep}")
    print(f"  Evaluation results — split: {split}")
    print(sep)
    print("  Per-class IoU:")
    for k in iou_keys:
        print(f"    {k:<28s}  {metrics[k]:.4f}")
    print("  Per-class Dice:")
    for k in dice_keys:
        print(f"    {k:<28s}  {metrics[k]:.4f}")
    print("  Summary:")
    for k in summary_keys:
        print(f"    {k:<28s}  {metrics[k]:.4f}")
    print("  Loss:")
    for k in loss_keys:
        if k in metrics:
            print(f"    {k:<28s}  {metrics[k]:.4f}")
    print(f"{sep}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a pretrained grassland segmentation checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to .ckpt (Lightning) or .pth (legacy) checkpoint.",
    )
    parser.add_argument(
        "--config",
        default="exp_outdoor_semseg00",
        help=(
            "Experiment config name under configs/experiments/ "
            "(default: exp_outdoor_semseg00)."
        ),
    )
    parser.add_argument(
        "--split",
        default="valid",
        choices=["train", "valid", "test"],
        help="Dataset split to evaluate on (default: valid).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size from config.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save metrics as a JSON file.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device override: 'cuda' or 'cpu' (auto-detected if not set).",
    )
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    cfg = parse_experiment_config(args.config)

    if args.batch_size is not None:
        cfg.dataset.batch_size = args.batch_size

    metrics = run_eval(cfg, args.checkpoint, args.split, device)
    print_metrics(metrics, args.split)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrics saved to: {args.output}")


if __name__ == "__main__":
    main()
