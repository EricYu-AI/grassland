""" DeepScene forest dataset for sematic segmentation """

from typing import Dict
import os
import cv2
from omegaconf import DictConfig

from .semseg_base import BaseSemsegReader


class SemsegAirLab(BaseSemsegReader):
    """General purpose semantic segmentation dataset"""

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
        empid = self._all_examples[idx]
        example = {"empid": empid}
        imfile = os.path.join(
            self._imagesrc, f"{empid}.{self.datacfg.image_format}"
        )
        # read_out = self.dexec.run(f"read_file {imfile}")
        # nparr = np.fromstring(read_out, np.uint8)
        # example["image"] = cv2.imdecode(nparr, cv2.IMREAD_COLOR)[..., ::-1]
        example["image"] = cv2.imread(imfile)[..., ::-1]

        segfile = os.path.join(
            self._semseg_src, f"{empid}.{self.datacfg.label_format}"
        )
        # read_out = self.dexec.run(f"read_file {segfile}")
        # example["segmask"] = cv2.imdecode(
        #     np.fromstring(read_out, np.uint8), -1
        # )
        example["segmask"] = cv2.imread(segfile, -1)

        return example
