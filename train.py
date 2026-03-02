"""Training entry point for grassland semantic segmentation."""

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import TensorBoardLogger

from dataset.base_dataloader import IDataLoader
from training.semseg_module import SemsegModule
from utils.config_utils import parse_experiment_config


def main() -> None:
    cfg = parse_experiment_config("exp_outdoor_semseg00")

    loaders = IDataLoader(cfg).get_loaders(("train", "valid"))

    module = SemsegModule(cfg)

    tb_logger = TensorBoardLogger(
        save_dir=cfg.train.train_folder,
        name="semseg",
    )

    callbacks = [
        ModelCheckpoint(
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            filename="best-{epoch:03d}-{val_loss:.4f}",
        ),
        ModelCheckpoint(
            every_n_epochs=10,
            save_top_k=-1,
            filename="ckpt-{epoch:03d}",
        ),
        EarlyStopping(
            monitor="val/loss",
            patience=6,
            mode="min",
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    # Automatically uses all available GPUs by default
    trainer = pl.Trainer(
        max_epochs=cfg.train.epochs,
        check_val_every_n_epoch=5,
        logger=tb_logger,
        callbacks=callbacks,
        log_every_n_steps=10,
        precision=16 if cfg.train.is_fp16_used else 32,
        num_sanity_val_steps=2,
    )

    trainer.fit(module, loaders["train"], loaders["valid"])


if __name__ == "__main__":
    main()
