""" Dataset utility library """

from typing import Any, Dict, Union
from abc import ABC, abstractmethod
from enum import Enum
from omegaconf import DictConfig, OmegaConf

from torch.utils.data import Dataset


class DatasetCategoryEnum(Enum):
    CLASSIFICATION = 0
    DETECTION2D = 1
    DETECTION3D = 2
    ReID = 3
    PERSON_PROFILE = 4
    SEMANTIC_SEGMENTATION = 5
    INSTANCE_SEGMENTATION = 6
    PANOPTIC_SEGMENTATION = 7


class EricDataset(Dataset, ABC):
    def __init__(self, **job) -> None:
        """Base dataset class.

        Args:
            data_cfg (DictConfig): dict of dataset configuration parameters
            augmentation (callable): albumentation augmentations
            preprocessing (callable): preporcessing function
            input_key (string): model input key name
            return_raw (bool): wheter return annotated raw example with gt
            return_type (str): one of ['raw', 'pq', 'proto', 'indexing', 'gt']
            dry_run (bool): debug mode. No preprocessing.
        """
        self.datacfg: DictConfig = job.get("data_cfg", OmegaConf.create())
        self.augmentation = job.get("augmentation", None)
        self.preprocessing = job.get("preprocessing", None)
        self.input_key = job.get("input_key", "image")
        self.return_raw = job.get("return_raw", False)
        self.return_type = job.get("return_type", "raw").lower()
        self.dry_run = job.get("dry_run", False)
        if self.dry_run:
            self.preprocessing = None

    @abstractmethod
    def __len__(self) -> int:
        pass

    @abstractmethod
    def __getitem__(self, idx: int) -> Union[Dict, Any]:
        pass
