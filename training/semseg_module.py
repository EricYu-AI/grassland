"""PyTorch Lightning module for semantic segmentation training."""

from typing import List, Dict
import torch
import pytorch_lightning as pl
from omegaconf import DictConfig
import torchvision

from ml.registry import MODELS
from models.model_utils import get_model
from training.losses import SegmentationLoss
from training.metrics import compute_semseg_metrics


class SemsegModule(pl.LightningModule):
    """Lightning module wrapping FPN segmentation model."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = get_model(cfg, MODELS, mode="train")
        self.criterion = SegmentationLoss(cfg)
        self.class_names: List[str] = ["background", "grass", "vegetation"]

        self._val_preds: List[torch.Tensor] = []
        self._val_targets: List[torch.Tensor] = []
        self._val_images: List[torch.Tensor] = []

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_step(
        self, batch: dict, batch_idx: int
    ) -> torch.Tensor:
        images = batch["image"]
        targets = batch["semseg"]

        preds = self.model(images)
        losses = self.criterion(preds, targets)

        self.log(
            "train/loss",
            losses["loss"],
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "train/loss_bce",
            losses["loss_bce"],
            on_step=True,
            on_epoch=True,
        )
        self.log(
            "train/loss_tversky",
            losses["loss_tversky"],
            on_step=True,
            on_epoch=True,
        )
        if "loss_focal" in losses:
            self.log(
                "train/loss_focal",
                losses["loss_focal"],
                on_step=True,
                on_epoch=True,
            )

        return losses["loss"]

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def on_validation_epoch_start(self) -> None:
        self._val_preds.clear()
        self._val_targets.clear()
        self._val_images.clear()

    def validation_step(
        self, batch: dict, batch_idx: int
    ) -> None:
        images = batch["image"]
        targets = batch["semseg"]

        preds = self.model(images)
        losses = self.criterion(preds, targets)

        self.log("val/loss", losses["loss"], on_epoch=True, prog_bar=True)
        self.log("val/loss_bce", losses["loss_bce"], on_epoch=True)
        self.log("val/loss_tversky", losses["loss_tversky"], on_epoch=True)
        if "loss_focal" in losses:
            self.log("val/loss_focal", losses["loss_focal"], on_epoch=True)

        self._val_preds.append(preds.detach().cpu())
        self._val_targets.append(targets.detach().cpu())
        # keep only the first batch of images for visualization
        if batch_idx == 0:
            self._val_images.append(images.detach().cpu())

    def on_validation_epoch_end(self) -> None:
        all_preds = torch.cat(self._val_preds, dim=0)
        all_targets = torch.cat(self._val_targets, dim=0)

        metrics = compute_semseg_metrics(
            all_preds, all_targets, self.class_names
        )
        for key, value in metrics.items():
            tag = f"val/{key}"
            self.log(tag, value, on_epoch=True, prog_bar=(key in ("mIoU",)))

        self._log_prediction_grid(all_preds, all_targets)

    def _log_prediction_grid(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        """Log a grid of GT vs prediction overlays to TensorBoard."""
        if not self._val_images:
            return

        tb = self.logger.experiment  # type: ignore[union-attr]
        images = self._val_images[0]  # first batch

        n = min(4, images.shape[0])
        images = images[:n]
        preds_n = preds[:n]
        targets_n = targets[:n]

        # Denormalize ImageNet-normalized images for display
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        rgb = (images * std + mean).clamp(0, 1)

        # Build GT overlay (grass=green, vegetation=cyan, background=dim)
        gt_overlay = self._make_overlay(rgb, targets_n[:, :-1])
        pred_overlay = self._make_overlay(rgb, (preds_n[:, :-1] > 0.5).float())

        # stack pairs: [rgb, gt, pred] for each sample
        pairs: List[torch.Tensor] = []
        for i in range(n):
            pairs.extend([rgb[i], gt_overlay[i], pred_overlay[i]])

        grid = torchvision.utils.make_grid(
            torch.stack(pairs), nrow=3, padding=2, normalize=False
        )
        tb.add_image(
            "val/pred_samples", grid, global_step=self.current_epoch
        )

    @staticmethod
    def _make_overlay(
        rgb: torch.Tensor, mask: torch.Tensor, alpha: float = 0.5
    ) -> torch.Tensor:
        """Overlay class masks on RGB images.

        Args:
            rgb:  [N, 3, H, W] in [0,1]
            mask: [N, C, H, W] binary (C = 3: background, grass, vegetation)
        Returns:
            [N, 3, H, W] blended image
        """
        colors = torch.tensor(
            [
                [0.3, 0.3, 0.3],  # background — dim gray
                [0.0, 1.0, 0.0],  # grass — green
                [0.0, 1.0, 1.0],  # vegetation — cyan
            ]
        )  # [C, 3]

        N, C, H, W = mask.shape
        overlay = torch.zeros_like(rgb)
        for c in range(C):
            m = mask[:, c : c + 1]  # [N, 1, H, W]
            color = colors[c].view(1, 3, 1, 1)
            overlay = overlay + m * color

        # normalize overlay to [0,1] range
        active = mask.sum(dim=1, keepdim=True).clamp(0, 1)
        blended = rgb * (1.0 - alpha * active) + overlay * alpha
        return blended.clamp(0, 1)

    # ------------------------------------------------------------------
    # Optimizer / scheduler
    # ------------------------------------------------------------------

    def configure_optimizers(self) -> Dict:
        opt_cfg = self.cfg.train.optimizer_params
        sched_cfg = self.cfg.train.scheduler_params

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=float(opt_cfg.lr),
            weight_decay=float(opt_cfg.weight_decay),
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(sched_cfg.factor),
            patience=int(sched_cfg.patience),
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }
