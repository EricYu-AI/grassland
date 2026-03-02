""" Base Dataset Loader """

import collections
from typing import List, Tuple, Union
from copy import deepcopy
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset, ConcatDataset, Sampler

from .input_proc import AugmentationBase, AttributeDict
from . import READERS


class IDataLoader:
    """Prototype Data Loader Class"""

    def __init__(self, cfg: DictConfig, debug: bool = False) -> None:
        """
        Args:
            cfg: experiment configurations
            debug: if True, dataset reader in debug mode disables preprocessing
        """
        self.cfg = deepcopy(cfg)
        self.dataset_info = {}
        self._prep_datasets()
        self.debug = debug

    def _prep_datasets(self) -> None:
        """prepare datasets with the following information filled to
        self.dataset_info, e.g.:
        {
            'train': PosixPath('...'),
            'valid': PosixPath('...'),
            'test': PosixPath('...')
        }
        """
        pass

    def get_single_dataset(
        self,
        cfg: DictConfig,
        mode: str,
        return_raw: bool = False,
    ) -> Dataset:
        """get dataset using prescribed dataset reader for given mode.

        Args:
            mode: str, one of ['train', 'valid', 'test']
            return_raw (bool): keep raw and intermedia processing
                               data in return for debugging purpose.
        Return:
            dataset object
        """
        _reader = READERS.get(cfg.dataset.datareader)

        if "augment" in cfg:
            aug = AugmentationBase(cfg)
            input_aug = aug.get_augmentation(mode)
            input_preproc = aug.preprocessing_fn
        else:
            input_aug = None
            input_preproc = None

        return _reader(
            mode=mode,
            return_type="gt",
            input_key=cfg.model.runner_params.input_key,
            data_cfg=cfg.dataset,
            augmentation=input_aug,
            preprocessing=input_preproc,
            return_raw=return_raw,
            dry_run=self.debug,
        )

    def get_concatenated_dataset(
        self,
        cfg: DictConfig,
        mode: str,
        return_raw: bool = False,
    ) -> Dataset:
        """get concatenated dataset for given mode.

        Args:
            mode: str, one of ['train', 'valid', 'test']
            return_raw (bool): keep raw and intermedia processing
                               data in return for debugging purpose.
        Return:
            dataset object
        """
        enlisted_datasets = []
        for _, dconf in cfg.entries.items():
            dconf.model = self.cfg.model
            enlisted_datasets.append(
                self.get_single_dataset(dconf, mode, return_raw)
            )
        concat_dataset = ConcatDataset(enlisted_datasets)
        if self.debug:
            print("Total number of datasets: ", len(concat_dataset.datasets))
            print("Total number of samples: ", len(concat_dataset))
        return concat_dataset

    def get_dataset(self, mode: str, return_raw: bool = False) -> Dataset:
        """get dataset based on dataset configurations

        Args:
            mode: str, one of ['train', 'valid', 'test']
            return_raw (bool): keep raw and intermedia processing
                               data in return for debugging purpose.
        Return:
            dataset object
        """
        if self.cfg.dataset.get("_nested_entries", False):
            return self.get_concatenated_dataset(
                self.cfg.dataset,
                mode,
                return_raw,
            )
        else:
            return self.get_single_dataset(
                self.cfg,
                mode,
                return_raw,
            )

    def get_datasets(self, modes: Union[Tuple, list, str] = ()) -> dict:
        """get multiple datasets
        Args:
            modes: list, multiple choices from ['train', 'valid', 'test']
        Return:
            A dict of dataset reader objects
        """
        if isinstance(modes, str):
            modes = [modes]
        dataset_cfg = self.cfg.dataset
        datasets = {}
        for m in modes:
            _dataset = self.get_dataset(m)
            if m in ["train", "valid"]:
                if self.cfg.train.is_fp16_used:
                    _batch_size = dataset_cfg.fp16_batch_size
                else:
                    _batch_size = dataset_cfg.batch_size
                _num_workers = dataset_cfg.num_workers
                _drop_last = dataset_cfg.drop_last
            else:
                _batch_size = self.cfg.infer.batch_size
                _num_workers = self.cfg.infer.num_workers
                _drop_last = False

            _dataset_info = {
                "dataset": _dataset,
                "batch_size": _batch_size,
                "num_workers": _num_workers,
                "drop_last": _drop_last,
            }

            datasets.update({m: _dataset_info})

        return datasets

    def get_loaders(
        self,
        modes: Union[Tuple, List, str] = (),
        sampler: Sampler = None,
        return_raw: bool = False,
    ) -> dict:
        """get dataset loaders
        Args:
            modes: tuple, multiple choices from ['train', 'valid', 'test']
        Return:
            A dict of torch.data.DataLoader objects
        """
        if isinstance(modes, str):
            modes = [modes]
        dataset_cfg = self.cfg.dataset
        loaders = collections.OrderedDict()
        for m in modes:
            _dataset = self.get_dataset(m, return_raw=return_raw)
            _need_shuffle = True if (m == "train" and not sampler) else False
            if m in ["train", "valid"]:
                if self.cfg.train.is_fp16_used:
                    _batch_size = dataset_cfg.fp16_batch_size
                else:
                    _batch_size = dataset_cfg.batch_size
                _num_workers = dataset_cfg.num_workers
                _drop_last = True
            else:
                _batch_size = self.cfg.infer.batch_size
                _num_workers = self.cfg.infer.num_workers
                _drop_last = False

            _use_sampler = (
                sampler(dataset=_dataset, batch_size=_batch_size)
                if sampler
                else sampler
            )

            _loader = DataLoader(
                _dataset,
                sampler=_use_sampler,
                batch_size=_batch_size,
                shuffle=_need_shuffle,
                num_workers=_num_workers,
                drop_last=_drop_last,
                collate_fn=self.cfg.dataset.get("collate_fn", None),
            )

            loaders.update({m: _loader})

        return loaders
