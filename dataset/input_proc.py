""" Data Augmentations and Preprocessing """
from typing import Callable, Any, Dict, Union
from copy import deepcopy
import yaml
import numpy as np
from omegaconf import DictConfig, OmegaConf
import albumentations as A

from models.encoders import get_preprocessing_fn
from ml.registry_lib import Registry
from utils.logger import logger


def _transforms_loader(r: Registry) -> None:
    # from torch.jit.frontend import UnsupportedNodeError

    try:
        import albumentations as m

        r.add_from_module(m, prefix=["A.", "albu."])

        from albumentations import pytorch as p

        r.add_from_module(p, prefix=["A.", "albu."])

    except ImportError as ex:
        logger.warning(
            "albumentations not available, to install albumentations, "
            "run `pip install albumentations`."
        )
        raise ex


AUGTRANSFORMS = Registry("transform")  # default config name_key = "transform"
AUGTRANSFORMS.late_add(_transforms_loader)


class AttributeDict(object):
    """
    A class to convert a nested Dictionary into an object with key-values
    accessibly using attribute notation (AttributeDict.attribute) instead of
    key notation (Dict["key"]). This class recursively sets Dicts to objects,
    allowing you to recurse down nested dicts (like: AttributeDict.attr.attr)
    """

    def __init__(self, **entries: dict) -> None:
        self.add_entries(**entries)

    def add_entries(self, **entries: dict) -> None:
        for key, value in entries.items():
            if isinstance(value, dict):
                self.__dict__[key] = AttributeDict(**value)
            else:
                self.__dict__[key] = value

    def __repr__(self) -> str:
        return yaml.dump(
            self.__dict__, sort_keys=False, default_flow_style=False
        )

    def __getitem__(self, key: str) -> Any:
        """
        Provides dict-style access to attributes
        """
        return getattr(self, key)

    def get(self, item: str, dft: Any = None) -> Any:
        if item in self.__dict__:
            return self[item]
        else:
            return dft

    def update(self, new_entries: dict) -> None:
        self.add_entries(**new_entries)

    def to_dict(self) -> dict:
        out_dict = {}
        for key, value in self.__dict__.items():
            if isinstance(value, AttributeDict):
                value = value.to_dict()
            out_dict[key] = value
        return out_dict


class Augmentor:
    """Augmentation abstraction to use with data dictionaries."""

    def __init__(
        self,
        dict_key: str,
        augment_fn: Callable,
        input_key: str = None,
        output_key: str = None,
        **kwargs,
    ) -> None:
        """
        Augmentation abstraction to use with data dictionaries.

        Args:
            dict_key (str): key to transform
            augment_fn (Callable): augmentation function to use
            input_key (str): ``augment_fn`` input key
            output_key (str): ``augment_fn`` output key
            **kwargs: default kwargs for augmentations function
        """
        self.dict_key = dict_key
        self.augment_fn = augment_fn
        self.input_key = input_key
        self.output_key = output_key
        self.kwargs = kwargs

    def __call__(self, dict_: dict) -> dict:
        """Applies the augmentation."""
        if self.input_key is not None:
            output = self.augment_fn(
                **{self.input_key: dict_[self.dict_key]}, **self.kwargs
            )
        else:
            output = self.augment_fn(dict_[self.dict_key], **self.kwargs)

        if self.output_key is not None:
            dict_[self.dict_key] = output[self.output_key]
        else:
            dict_[self.dict_key] = output
        return dict_


class AugmentorCompose:
    """Compose augmentors."""

    def __init__(self, key2augment_fn: Dict[str, Callable]) -> None:
        """
        Args:
            key2augment_fn (Dict[str, Callable]): mapping from input key
                to augmentation function to apply
        """
        self.key2augment_fn = key2augment_fn

    def __call__(self, dictionary: dict) -> dict:
        """
        Args:
            dictionary (dict): item from dataset

        Returns:
            dict: dictionaty with augmented data
        """
        results = {}
        for key, augment_fn in self.key2augment_fn.items():
            results = {**results, **augment_fn({key: dictionary[key]})}

        return {**dictionary, **results}


class AugmentationBase(object):
    """Base data augmentation and preprossing for semantic segmentations"""

    def __init__(
        self,
        cfg: Union[AttributeDict, DictConfig, Dict],
        preprocessing_fn: Callable[[], None] = None,
    ) -> None:
        """Initialize augmentation class

        Args:
            cfg (AttributeDict): job configuration dict
            preprocessing_fn: Replacing preprocessing function if not specified
                              by model.
        """
        self.cfg = OmegaConf.create(cfg) if isinstance(cfg, dict) else cfg
        self._get_transforms()
        if preprocessing_fn:
            self.preprocessing_fn = preprocessing_fn

    @staticmethod
    def _get_transform(**params) -> Callable:
        key_value_flag = params.pop("_key_value", False)

        if key_value_flag:
            transforms_composition = {
                key: AugmentationBase._get_transform(**params_)
                for key, params_ in params.items()
            }

            transform = AugmentorCompose(
                {
                    key: Augmentor(
                        dict_key=key,
                        augment_fn=transform,
                        input_key=key,
                        output_key=key,
                    )
                    for key, transform in transforms_composition.items()
                }
            )
        else:
            if "transforms" in params:
                transforms_composition = [
                    AugmentationBase._get_transform(**transform_params)
                    for transform_params in params["transforms"]
                ]
                params.update(transforms=transforms_composition)

            transform = AUGTRANSFORMS.get_from_params(**params)

        return transform

    def _get_mode_transforms(self, mode: str = None) -> Callable:
        """Returns transform for a given mode.

        Args:
            mode (str): one of ["train", "valid", "test"]
        """
        transform_params = deepcopy(
            self.cfg.augment.get("transform_params", {})
        )
        key_value_flag = transform_params.pop("_key_value", False)
        if key_value_flag:
            transform_params = transform_params.get(mode, {})
        if transform_params:
            return self._get_transform(**transform_params)
        else:
            return None

    def _get_transforms(self) -> None:
        """Define preprocessing and augmentations"""
        ## model based preprocessing
        encoder_name = "resnext50_32x4d"
        pretrained = "imagenet"
        model_cfg = self.cfg.get("model", {})
        if model_cfg and model_cfg.get("model_args", {}):
            encoder_name = self.cfg.model.model_args.encoder_name
            pretrained = self.cfg.model.model_args.encoder_weights
        self.preprocessing_fn = get_preprocessing_fn(encoder_name, pretrained)

        ### augmentation
        self.aug_transforms = {"train": None, "valid": None, "test": None}
        for key in self.aug_transforms.keys():
            composed_aug = self._get_mode_transforms(key)
            if composed_aug:
                self.aug_transforms[key] = [*composed_aug]

    def get_preprocessing(self) -> A.Compose:
        """Construct preprocessing transform
        Return:
            transform: albumentations.Compose
        """

        def channel_first(x: Any, **kwargs) -> Any:
            if len(x.shape) > 2:
                return x.transpose(2, 0, 1).astype("float32")
            else:
                return x.astype("int64")  # used with nllloss

        _transform = [
            A.Lambda(name="mdl_input", image=self.preprocessing_fn),
            A.Lambda(
                name="channel_first", image=channel_first, mask=channel_first
            ),
        ]
        return A.Compose(_transform)

    def get_augmentation(self, mode: str) -> A.Compose:
        """combine all augmentations into one single pipeline
        Args:
            mode (str): one of ["train", "valid", "test"]
        Return:
            transform: albumentations.Compose
        """
        augment_cfg = OmegaConf.to_container(self.cfg.augment)
        mode_transforms = self.aug_transforms.get(mode, [])
        if mode_transforms:
            return A.Compose(
                mode_transforms,
                bbox_params=augment_cfg.get("bbox_params", None),
                keypoint_params=augment_cfg.get("keypoint_params", None),
                additional_targets=augment_cfg.get("additional_targets", None),
            )
        else:
            return None


def simple_preprocessing(preprocessing_fn: Callable = None) -> A.Compose:
    """Construct simple preprocessing transform
    Return:
        transform: albumentations.Compose
    """
    _preprocessing_fn = (
        preprocessing_fn
        if preprocessing_fn
        else get_preprocessing_fn("resnext50_32x4d", "imagenet")
    )

    def channel_first(x: Any, **kwargs) -> Any:
        if len(x.shape) == 3 and isinstance(x, np.ndarray):
            return x.transpose(2, 0, 1).astype("float32")

    _transform = [
        A.Lambda(name="mdl_input", image=_preprocessing_fn),
        A.Lambda(
            name="channel_first", image=channel_first, mask=channel_first
        ),
    ]
    return A.Compose(_transform)
