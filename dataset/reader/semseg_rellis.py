""" DeepScene forest dataset for sematic segmentation """

from typing import Dict
import os
import cv2
from omegaconf import DictConfig

from .semseg_base import BaseSemsegReader


class SemsegRELLIS(BaseSemsegReader):
    def __init__(
        self,
        data_cfg: DictConfig,
        mode: str,
        **baseargs,
    ) -> None:
        super().__init__(data_cfg=data_cfg, mode=mode, **baseargs)

    def _rawdata_at_idx(self, idx: int) -> Dict:
        """read raw dataset example w.r.t _all_examples at index
        Return:
            dict with fields: empid, image, segmask
        """
        imfile = self._all_examples[idx]

        example = {"empid": os.path.basename(imfile)[:-5]}
        example["image"] = cv2.imread(imfile)[..., ::-1]

        segfile = imfile.replace("images", "label_id")
        segfile = segfile.replace(".jpg", ".png")
        example["segmask"] = cv2.imread(segfile, -1)

        segfile = segfile.replace("label_id", "label_color")
        example["segmask_bgr"] = cv2.imread(segfile, -1)

        return example
