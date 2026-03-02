# flake8: noqa
from pathlib import Path
import shutil
import cv2


def main() -> None:
    home = Path("~").expanduser()
    rellis_path = home / "mlData/outdoor/RELLIS_3D"
    image_path = rellis_path / "Rellis_3D_pylon_camera_node/Rellis-3D"
    label_rgb_path = (
        rellis_path / "Rellis_3D_pylon_camera_node_label_color/Rellis-3D"
    )
    label_id_path = (
        rellis_path / "Rellis_3D_pylon_camera_node_label_id/Rellis-3D"
    )

    """ Based on the following test, original annotation labeled every two
        consecutive images. Downsample 1/5 further look good.
    """
    subset = image_path / "00000" / "pylon_camera_node"
    subset_label = label_rgb_path / "00000" / "pylon_camera_node_label_color"
    all_labels = subset_label.glob("*.png")
    all_labels = sorted(list(all_labels))
    # for i in range(0, len(all_labels), 5):
    #     anf = all_labels[i]
    #     print(anf.stem)
    #     imf = subset / f"{anf.stem}.jpg"
    #     im = cv2.imread(str(imf))
    #     an = cv2.imread(str(anf))
    #     print(an.shape)
    #     cv2.imshow("example", im)
    #     cv2.imshow("label", an)
    #     key = cv2.waitKey(0)
    #     if key == 27:
    #         break

    """Now, reorganize sample 1/5 of the original annotated dataset
    """
    subsets = ["00000", "00001", "00002", "00003", "00004"]
    for sub in subsets:
        subset_path = image_path / sub / "pylon_camera_node"
        subset_label = label_rgb_path / sub / "pylon_camera_node_label_color"
        subset_id = label_id_path / sub / "pylon_camera_node_label_id"

        out_img_path = rellis_path / "images" / sub
        out_rgb_label = rellis_path / "label_color" / sub
        out_id_label = rellis_path / "label_id" / sub
        out_img_path.mkdir(parents=True)
        out_rgb_label.mkdir(parents=True)
        out_id_label.mkdir(parents=True)

        all_labels = subset_label.glob("*.png")
        all_labels = sorted(list(all_labels))

        for i in range(0, len(all_labels), 5):
            anf = all_labels[i]
            aif = subset_id / f"{anf.stem}.png"
            imf = subset_path / f"{anf.stem}.jpg"

            to_imf = out_img_path / imf.name
            to_anf = out_rgb_label / anf.name
            to_aif = out_id_label / aif.name
            shutil.copy(imf, to_imf)
            shutil.copy(anf, to_anf)
            shutil.copy(aif, to_aif)


if __name__ == "__main__":
    main()
