""" Base dataset reader for sematic segmentation """
from typing import Dict, Union, Any
from pathlib import Path
import numpy as np
from omegaconf import DictConfig

from dataset.base import EricDataset


class BaseSemsegReader(EricDataset):
    """General purpose semantic segmentation dataset"""

    def __init__(
        self,
        data_cfg: DictConfig,
        mode: str,
        **baseargs,
    ) -> None:
        """
        Args:
            data_cfg: dataset configuration information
            mode: ["train", "valid", "test"]

        Base Args:
            augmentation (None): albumentation augmentations
            preprocessing (None): preporcessing function
            input_key ("image"): model input key name
            return_raw (False): wheter return annotated raw example with gt
            return_type ("raw"): one of ['raw', 'indexing', 'gt']
            dry_run (False): debug mode. No preprocessing.

        """
        super().__init__(data_cfg=data_cfg, **baseargs)
        reader_pars = data_cfg.reader_pars
        if mode not in reader_pars.datasets.keys():
            raise ValueError("//E: Undefined mode for dataset!")

        self.mode = mode
        if mode == "mini":
            _data_source = reader_pars.mini_source
        else:
            _data_source = reader_pars.data_source

        home = Path(_data_source)
        if reader_pars.datasets[mode] is not None:
            if "partition" in reader_pars.datasets[mode]:
                """partition by file
                Assume the label file can be parsed from the image file path
                """
                partition_file = home / reader_pars.datasets[mode].partition
                with open(partition_file, "r") as pf:
                    self._all_examples = [line.strip() for line in pf.readlines()]
            elif "image_path" in reader_pars.datasets[mode]:
                """partition by folder
                Assume the same example id hold for both image and label
                """
                self._imagesrc = home / reader_pars.datasets[mode].image_path
                _all_examples = self._imagesrc.glob(f"*.{data_cfg.image_format}")
                self._all_examples = [x.stem for x in _all_examples]

                self._semseg_src = home / reader_pars.datasets[mode].semseg_label
            else:
                raise NotImplementedError("//E: reader mode unknown!")
        else:
            self._all_examples = []

        self.n_examples = len(self._all_examples)
        self.coi = self.datacfg.get("class_of_interest", [])
        for cls in self.coi:
            if cls["category"] != "background":
                cls["code"] = self.datacfg.classes[cls["category"]]

    def __len__(self) -> int:
        return self.n_examples

    def _gt_example(self, emp: Dict) -> Dict:
        """Produce train/val example from annotated raw example
        Args:
            emp: one annotated raw example with fields:
                ["empid", "image", "segmask"]
            where the encoding method for segmask varies w.r.t datasets

        Returns:
            One train/valid example after augmentation and preprocessing.
            No preprocessing if dry_run == True
            If return_raw, then return augmented raw exmaple beside gt example
        """

        ### extract classes-of-interest and add background if not binary
        """ If not binary, append background at the last channel
            mask: ndarray of shape (imh, imw, n_SegCN) one-hot encoded
        """
        mh, mw = emp["segmask"].shape[:2]
        color_coded_mask = len(emp["segmask"].shape) == 3
        if self.coi:
            masks = []
            for cls in self.coi:
                if cls["category"] == "background":
                    continue
                _mask = np.zeros((mh, mw), dtype=bool)
                if cls["code"] is not None:
                    for code in cls["code"]:
                        if color_coded_mask:
                            code_mask = (emp["segmask"] == code).all(axis=2)
                        else:
                            code_mask = emp["segmask"] == code
                        _mask = np.logical_or(_mask, code_mask)
                masks.append(_mask)
            mask = np.stack(masks, axis=0).astype(np.float32)
            background = 1 - mask.sum(axis=0, keepdims=True)
            mask = np.concatenate((background, mask), axis=0)
        else:
            mask = emp["segmask"].astype(np.float32)

        ### Albumentation
        result = {}
        img = emp["image"].copy()
        if self.augmentation:
            transformed = self.augmentation(
                image=emp["image"], mask=mask.transpose(1, 2, 0)
            )
            result[self.input_key] = transformed["image"]
            result["semseg"] = transformed["mask"].transpose(2, 0, 1)
        else:
            result[self.input_key] = img
            result["semseg"] = mask

        ### apply preprocessing
        if self.preprocessing:
            impp = self.preprocessing(result["image"])
            result["image"] = impp.transpose(2, 0, 1).astype(np.float32)

        ### output
        if self.return_raw:
            """When return_raw is true, the original example
            (without augmentation and preprocessing) is also returned.
            This is mainly useful for studying the dataset.
            This is also used in evaluation result exporting to report
            information from the original data example.
            """
            return result, emp
        else:
            return result

    def _rawdata_at_idx(self, idx: int) -> Dict:
        """read raw dataset example w.r.t _all_examples at index
        Return:
            dict with fields: empid, image, segmask
        """
        empid = self._all_examples[idx]
        example = {"empid": empid, "image": None, "segmask": None}
        return example

    def __getitem__(self, idx: int) -> Union[Dict, Any]:
        example = self._rawdata_at_idx(idx)

        if self.return_type == "gt":
            return self._gt_example(example)
        else:
            return example
