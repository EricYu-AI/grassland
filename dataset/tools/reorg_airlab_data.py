from pathlib import Path
import shutil


def main() -> None:
    home = Path("~").expanduser()
    airlab_path = home / "mlData/outdoor/Airlab_yamaha_v0"

    for mode in ["train", "valid"]:
        image_dir = airlab_path / "images" / mode
        annot_dir = airlab_path / "annotations" / mode
        image_dir.mkdir(parents=True)
        annot_dir.mkdir(parents=True)

        dataset_path = airlab_path / mode
        for example in dataset_path.iterdir():
            if example.is_dir():
                print(example)
                imf = example / "rgb.jpg"
                to_imf = image_dir / f"{example.name}.jpg"
                anf = example / "labels.png"
                to_anf = annot_dir / f"{example.name}.png"
                shutil.copy(imf, to_imf)
                shutil.copy(anf, to_anf)


if __name__ == "__main__":
    main()
