from pathlib import Path
import os

home = Path("~").expanduser()
data_path = home / "mlData/outdoor/freiburg_forest_annotated"
train_labels = data_path / "GT_color"

all_labels = train_labels.glob("*.png")
for label in all_labels:
    label_stem = label.stem
    if "_Clipped" in label_stem:
        label_file = str(label)
        new_label_file = label_file.replace("_Clipped", "_mask")
        print(new_label_file)
        os.rename(label_file, new_label_file)
