from typing import Dict
from omegaconf import DictConfig
from torch import nn


def get_model(
    config: DictConfig, MODELS: Dict[str, nn.Module], mode: str = "train"
) -> nn.Module:
    """**Note**:
    activation: set None for logits, default 'sigmoid',
                use 'softmax2d' for multicalss segmentation
    Do not set `activation=` parameter, here the model shall return
    logits using default `activation=None`. The activation function,
    ['sigmoid', 'softmax2d', etc.] shall be set for each individual
    loss and metric. All the loss and metric functions defined in
    Catalyst has a default 'sigmoid` activation already!
    """
    model_cfg = config.model
    if model_cfg.model_name not in MODELS:
        raise ValueError("/-E-/: undefined model architecture!")
    model = MODELS.get(model_cfg.model_name)

    if model_cfg.classification.active:
        classes_ = config.dataset.class_of_interest
        n_classes_ = len(classes_) if classes_ else config.dataset.num_class
        aux_params = dict(
            pooling=model_cfg.classification.pooling,
            dropout=model_cfg.classification.dropout,
            activation=model_cfg.classification.activation,
            classes=n_classes_,  # define number of output labels
        )
        model_cfg.model_args.update({"aux_params": aux_params})

    if model_cfg.segmentation.active and hasattr(
        config.dataset, "segmentation_params"
    ):
        ### accompanying segmetnation job
        aux_params = {
            "classes": len(config.dataset.segmentation_params.classes),
            "activation": model_cfg.segmentation.activation,
        }
        model_cfg.model_args.update({"segmentation_pars": aux_params})

    if hasattr(config.dataset, "class_of_interest"):
        model_cfg.model_args.classes = len(config.dataset.class_of_interest)
    elif hasattr(config.dataset, "num_classes"):
        model_cfg.model_args.classes = config.dataset.num_classes
    else:
        raise NotImplementedError
    model_args = model_cfg.model_args
    if not mode.lower() == "train" and "model_args_valid" in model_cfg:
        model_args.update(model_cfg["model_args_valid"])
    arg_type = model_cfg.get("model_arg_type", "kwargs")
    if arg_type.lower() == "kwargs":
        return model(**model_args)
    else:
        return model(model_args)
