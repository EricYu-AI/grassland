# Semantic Segmentation for Grassland Area Detections

This project used computer vison and deep semantic segmentation model to find grassland areas in robotic based perception camera.

## Datasets

To train the deep semantic segmentation model, the following datasets were used:

- Airlab: Yamaha-CMU Off-Road dataset
- DeepScene: Freiburg Forest dataset
- TAS500: Unstructured Scene Understanding dataset
- Rellis-3D dataset
- RUGD dataset

Refer to script `dev/dev_grassland_dataloader.py` for my data loading methods.

## Model

A Feature-Pyramid Network (FPN) model was used in this project. The model is defined in script `models/fpn/model.py`.

Also, refer to my script `dev/dev_model.py` for the model development details.


## Experiment and model training

For this project, I used my own structure configuration method. Each configuraton yaml file focused on one area of the experiment settings. Starting from the experiment configuration file `configs/experiments/exp_outdoor_semseg00.yaml`, configurations for other areas, like datasets, model, data augmentation, evaluation metrics are prescribed with their individual configuration yaml files in corresponding fields of the experiment configurations.

For examples,`model: mdl_semseg_00` tells that the experiment use configuration file `configs/model/mdl_semseg_00.yaml` for model configuration.

In dataset entries, the following configuration section tells that, for dataset Rellis, the dataset configuration use `configs/data/outdoor_rellis_semseg.yaml` and its corresponding data augmentation is configured by `configs/augment/augment_outdoor_semseg_00.yaml`.

```yaml
rellis:
    data: outdoor_rellis_semseg
    augment: augment_outdoor_semseg_00
```

For model training, the loss computation configuration is planned in `configs/criterion/loss_semseg_00.yaml`.

One thing to be aware of: The current experiment config has num_classes: 3, which causes the model to output
  3 channels — but the dataloader returns 4-channel semseg targets (background, grass, vegetation, ignored).
The losses and metrics were written to handle this robustly (_split_active always derives active channels
from target.shape[1] - 1), so training will work either way.

However, if you want the model to also predict an ignored channel (as the plan originally described), change
  this in configs/experiments/exp_outdoor_semseg00.yaml:
num_classes: 3  →  num_classes: 4

To start training:

```bash
python train.py

tensorboard --logdir temp_out/train_logs/semseg/
```


## Standalone model evaluation

Usage:

```bash
python eval_semseg.py --checkpoint path/to/best.ckpt
python eval_semseg.py --checkpoint path/to/best.ckpt --split valid \
    --config exp_outdoor_semseg00 --batch-size 8 --output metrics.json
```

Key design decisions:
- Metrics reported: per-class IoU & Dice for background/grass/vegetation, plus mIoU, mDice (from
compute_semseg_metrics), and averaged loss/loss_bce/loss_tversky over all batches.
- CLI args:
  - --checkpoint (required) — path to checkpoint
  - --config — experiment name, default exp_outdoor_semseg00
  - --split — train / valid / test, default valid
  - --batch-size — overrides config value (useful to avoid OOM)
  - --output — saves metrics as JSON
  - --device — auto-detected if not specified


Also carried out eval using the Bechmark-I checkpoint:

```bash
> python eval_semseg.py --checkpoint workspace/grassland/train_logs/a622875/checkpoints/best.pth
Device: cuda
Loaded checkpoint: workspace/grassland/train_logs/a622875/checkpoints/best.pth
Split 'valid': 1134 samples, 70 batches
  batch 70/70

================================================
  Evaluation results — split: valid
================================================
  Per-class IoU:
    iou/background                0.8795
    iou/grass                     0.8451
    iou/vegetation                0.9059
  Per-class Dice:
    dice/background               0.9359
    dice/grass                    0.9161
    dice/vegetation               0.9506
  Summary:
    mIoU                          0.8768
    mDice                         0.9342
  Loss:
    loss                          0.2275
    loss_bce                      0.1227
    loss_tversky                  0.1048
================================================

```

## Demonstration

[![Demo video](materials/demo.png)](materials/grassland_demo_640x.mp4)
