"""Eric's semantic segmentation project: inference."""

from pathlib import Path
from typing import Dict
from functools import partial
from omegaconf import OmegaConf
import torch
import cv2

from ml.registry import MODELS
from models.model_utils import get_model
from utils.data_utils import (
    resize_im,
    preprocess_input,
    show_wz_mask_oi,
    read_input,
)


class InferEngine(object):
    """ML Inference Engine."""

    def __init__(
        self, cfg: dict, model_path: str, verboselevel: int = 1
    ) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if verboselevel > 0:
            print(f"device: {self.device}")

        self.model = get_model(cfg, MODELS, mode="eval")
        self.model.to(self.device)
        if verboselevel > 1:
            print(self.model)
        model_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(model_dict["model_state_dict"])
        self.model.eval()

    def infer(self, emp: Dict) -> torch.Tensor:
        """Inference."""
        imt = emp["image"].to(self.device)
        return self.model.predict(imt)


def main() -> None:

    # configurations
    logpath = Path("/media/hai/hai/MaxEric_Backups/EricYu/backups/grassland/train_logs")
    exp = "20220220_1145_a622875"
    logdir = logpath / exp
    config_file = logdir / "experiment.yaml"
    cfg = OmegaConf.load(config_file)
    print(OmegaConf.to_yaml(cfg))

    # model
    model_path = logdir / "checkpoints/best.pth"
    if not model_path.is_file():
        raise ValueError("//E: invalid model checkpoint path!")
    ie = InferEngine(cfg, model_path)
    resize_fn = partial(resize_im, method=cv2.INTER_NEAREST, rt=1.0)

    imdir = Path("/media/hai/hai/MaxEric_Backups/EricYu/backups/grassland/outdoor_datasets/RELLIS_3D/images/00004")
    image_files = sorted([str(f) for f in imdir.glob("**/*.jpg")])

    use_tensor = True
    for imf in image_files:
        print(f"processing {imf} ...")
        iminp, im = read_input(
            str(imf),
            preprocess_input,
            resize_fn,
            with_org=True,
            use_tensor=use_tensor,
        )

        print(f"input image shape: {iminp.shape}")
        print(f"input image dtype: {iminp.dtype}")
        print(f"input image min: {iminp.min()}")
        print(f"input image max: {iminp.max()}")

        emp = {"image": iminp}
        pred = ie.infer(emp)
        mask = pred[0].detach().cpu().numpy()

        

        mask[mask > 0.5] = 1
        mask[mask <= 0.5] = 0

        semseg_im = show_wz_mask_oi(
            im,
            mask,
            channel_ids=[1, 2],
            channel_colors=[(0, 255, 0), (0, 255, 255)],
        )

        cv2.imshow("pred_mask", semseg_im)
        cv2.imshow("example", im)
        key = cv2.waitKey(15)
        if key == 27:
            break
        if key == 32:
            cv2.waitKey(0)


if __name__ == "__main__":
    main()
