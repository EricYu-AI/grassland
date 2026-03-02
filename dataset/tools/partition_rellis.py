from pathlib import Path


def main() -> None:
    home = Path("~").expanduser()
    rellis_path = home / "mlData/outdoor/RELLIS_3D"
    train = ["00000", "00001", "00002", "00003"]
    val = ["00004"]

    """Use 00000~00003 as the train set, 00004 as the val set
    """
    partition_file = rellis_path / "train.lst"
    with open(partition_file, "w") as f:
        for sub in train:
            out_img_path = rellis_path / "images" / sub
            all_images = out_img_path.glob("*.jpg")
            for item in all_images:
                path = str(item.relative_to(home))
                f.write("%s\n" % path)

    partition_file = rellis_path / "val.lst"
    with open(partition_file, "w") as f:
        for sub in val:
            out_img_path = rellis_path / "images" / sub
            all_images = out_img_path.glob("*.jpg")
            for item in all_images:
                path = str(item.relative_to(home))
                f.write("%s\n" % path)


if __name__ == "__main__":
    main()
