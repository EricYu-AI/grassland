from pathlib import Path


def main() -> None:
    home = Path("~").expanduser()
    rugd_path = home / "mlData/outdoor/RUGD"
    image_path = rugd_path / "images"

    partition_train = rugd_path / "train.lst"
    train_file = open(partition_train, "w")
    partition_val = rugd_path / "val.lst"
    val_file = open(partition_val, "w")

    train_stride = 3
    val_stride = 7

    for subset in image_path.iterdir():
        all_images = []
        if subset.is_dir():
            all_images = sorted(list(subset.glob("*.png")))
        for i in range(1, len(all_images)):
            if i % train_stride == 0:
                path = all_images[i].relative_to(home)
                train_file.write("%s\n" % path)
            elif i % val_stride == 0:
                path = all_images[i].relative_to(home)
                val_file.write("%s\n" % path)
    train_file.close()
    val_file.close()


if __name__ == "__main__":
    main()
