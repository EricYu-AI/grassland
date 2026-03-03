# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Semantic segmentation system for detecting grassland areas in outdoor robotic perception. Uses a Feature Pyramid Network (FPN) model trained on 5 outdoor datasets: RELLIS-3D, RUGD, DeepScene (Freiburg Forest), Airlab (Yamaha-CMU Off-Road), and TAS500.

**Status:** Training scripts are not yet complete. The dataloader, model, and inference pipeline are functional; loss computation and training loop are pending.

## Commands

**Linting and formatting:**
```bash
black .                        # Format (79 char line length)
flake8 .                       # Lint
pyright .                      # Type check
pre-commit run --all-files     # Run all hooks
```

**Development/testing (no formal test suite — use dev scripts):**
```bash
python dev/dev_grassland_dataloader.py   # Test dataloader + visualize batches
python dev/dev_model.py                  # Test model forward pass
python infer_semseg.py                   # Run inference on RELLIS-3D
```

## Architecture

### Configuration System

The experiment is defined by a top-level YAML in `configs/experiments/` that references sub-configs by name:

```
configs/experiments/exp_outdoor_semseg00.yaml
  └─ model: mdl_semseg_00          → configs/model/mdl_semseg_00.yaml
  └─ dataset.entries.rellis.data: outdoor_rellis_semseg → configs/data/outdoor_rellis_semseg.yaml
  └─ dataset.entries.rellis.augment: augment_outdoor_semseg_00 → configs/augment/...
  └─ criterion: loss_semseg_00     → configs/criterion/loss_semseg_00.yaml
```

Configs are parsed by `utils/config_utils.py` using OmegaConf into a merged `DictConfig`. To change datasets, models, or augmentations, edit the relevant YAML files — not the Python code.

### Data Loading

`dataset/base_dataloader.py` is the entry point. It instantiates dataset readers (one per dataset) via the `READERS` registry (`ml/registry.py`), applies Albumentations transforms, and returns PyTorch `DataLoader` objects. Each dataset reader lives in `dataset/reader/` and maps raw class IDs to unified semantic categories (background, grass, vegetation, pavement, obstacles, sky, ignored).

### Model

`models/fpn/model.py` defines the FPN:
- **Encoder**: ResNet34 with ImageNet pretrained weights (`models/encoders/`)
- **Decoder**: `models/fpn/decoder.py` — builds feature pyramid P1–P5, fuses with lateral connections
- **Head**: 1×1 Conv → 4× bilinear upsample → `[B, num_classes, H, W]`

Models are registered in `MODELS` registry (`ml/registry.py`) under the name `vmm.FPN`.

### Registry Pattern

`ml/registry.py` holds two registries: `MODELS` and `LOADERS`. Components self-register via decorators. Use `ml/registry_lib.py` for the underlying registry implementation. This is how the config string `"vmm.FPN"` maps to the actual class.

### Class Mapping

Each dataset config defines a `classes` mapping (raw dataset IDs → semantic category) and a `class_of_interest` list that controls the output label ordering. All datasets unify to the same set of output classes for multi-dataset training.
