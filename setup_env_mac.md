# Run study_model.ipynb on a new MacBook

These steps target an Apple silicon MacBook and run inference on the CPU. The repository includes the example photograph. You’ll also need the saved experiment configuration and trained checkpoint from the backup in step 4. You can skip downloading the training datasets.

## 1. Install Python and Git

Open **Terminal** on the Mac and run `uname -m`. These package instructions assume it prints `arm64`. If an M-series Mac reports `x86_64`, reopen Terminal with “Open using Rosetta” disabled.

Install Apple’s Command Line Tools, which include Git. Complete the installer before continuing. If Terminal says the tools are already installed, continue.

```bash
xcode-select --install
```

Install Homebrew and run the shell setup commands printed under **Next steps** so Terminal can find `brew`. Use Homebrew to install pyenv and the libraries needed to build Python. [Homebrew installer](https://brew.sh/) · [pyenv installation guide](https://github.com/pyenv/pyenv#installation)

```bash
brew install pyenv openssl@3 readline sqlite3 xz zlib
git --version
```

Enable pyenv in zsh. Run this block once on the new Mac, then wait for the new shell prompt.

```bash
echo 'eval "$(pyenv init - zsh)"' >> ~/.zshrc
exec zsh -l
```

Install the latest Python 3.12 patch release known to pyenv. This matches the notebook’s Python minor version.

```bash
pyenv install -s 3.12
```

## 2. Clone the repository

```bash
mkdir -p ~/Projects
cd ~/Projects
git clone https://github.com/EricYu-AI/grassland.git
cd grassland
ls study_model.ipynb example_img.jpg
```

If GitHub requests credentials, use an account with repository access and a personal access token as the HTTPS password. Run the remaining Terminal commands from this `grassland` directory so Python can find the local modules and the example image.

## 3. Create the virtual environment and install the packages

From the cloned repository, select the installed patch release. This writes its exact version to `.python-version` for this project. Check that `python --version` prints `Python 3.12.x` and `pyenv which python` points into pyenv’s `versions` directory.

```bash
pyenv local "$(pyenv latest 3.12)"
python --version
pyenv which python
```

Create the notebook environment with that interpreter, activate it, and install the packages.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  numpy==2.2.6 matplotlib omegaconf PyYAML rich albumentations==2.0.8 jupyterlab ipykernel
```

Torch and Torchvision are a matched macOS pair. The repository’s model registry also imports the data loader, which brings in Albumentations, PyYAML, and Rich even for this single-image example. [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v291)

Albumentations pulls in headless OpenCV. The point picker needs desktop OpenCV, and both distributions write to the same `cv2` directory. In the activated environment, remove the headless build first, then install the desktop build.

```bash
python -m pip uninstall -y opencv-python-headless
python -m pip install opencv-python==4.12.0.88
python -m ipykernel install --sys-prefix --name grassland --display-name "Python (grassland)"
```

Check the actual imports, image loading, and window support before opening Jupyter. The last two lines should show the path ending in `grassland/.venv/bin/python` and the macOS GUI backend `COCOA`. A later `pip check` may report the headless distribution missing because Albumentations declares that package name explicitly.

```bash
python - <<'PY'
import sys
import cv2, matplotlib.pyplot, numpy, torch, torchvision
from omegaconf import OmegaConf
from ml.registry import MODELS
from models.model_utils import get_model
from utils.data_utils import resize_im, show_wz_mask_oi

assert "vmm.FPN" in MODELS
assert cv2.imread("example_img.jpg") is not None
print(sys.executable)
print(next(line.strip() for line in cv2.getBuildInformation().splitlines()
           if line.strip().startswith("GUI:")))
PY
```

## 4. Copy the saved experiment to the Mac

On the original machine, the experiment is under:

```text
/media/hai/hai/MaxEric_Backups/EricYu/backups/grassland/train_logs/20220220_1145_a622875/
```

On the Mac, create the destination directories:

```bash
mkdir -p ~/grassland-data/train_logs/20220220_1145_a622875/checkpoints
open ~/grassland-data/train_logs/20220220_1145_a622875
```

Using Finder and the mounted backup drive or a transfer from the original machine, copy **experiment.yaml** from the saved run and **best.pth** from its checkpoints folder. Keep this layout:

```text
~/grassland-data/train_logs/20220220_1145_a622875/
├── experiment.yaml
└── checkpoints/
    └── best.pth
```

Verify both copies in Terminal. The checkpoint is about 89 MiB.

```bash
run_dir=~/grassland-data/train_logs/20220220_1145_a622875
ls -lh "$run_dir/experiment.yaml" "$run_dir/checkpoints/best.pth"
```

## 5. Open the notebook and run inference

```bash
jupyter lab study_model.ipynb
```

1. In JupyterLab, click the kernel name at the top right and choose **Python (grassland)**.
2. In the cell beginning `# configurations`, replace the Linux `logpath = ...` line with the line below. Keep `exp = "20220220_1145_a622875"`.

   ```python
   logpath = Path.home() / "grassland-data" / "train_logs"
   ```

3. In the same cell, immediately after `cfg = OmegaConf.load(config_file)`, add the line below. This skips a separate ImageNet weights download during model construction. The next model cell loads the trained encoder and decoder from your checkpoint.

   ```python
   cfg.model.model_args.encoder_weights = None
   ```

4. Save the notebook, keep its existing `device = torch.device("cpu")`, and choose **Run → Run All Cells**. With the supplied image and checkpoint, look for `segmentation output shape: torch.Size([1, 3, 1184, 1920])` and a colored segmentation overlay.
5. At **Embedding Study**, execution waits for two left-clicks in a separate OpenCV window on the Mac desktop. Bring that window forward and click two image locations. The remaining cells mark your points and print their feature-vector cosine similarity. Esc cancels the selection. To try again, rerun the point-selection cell and the cells below it.

For later sessions, open Terminal and run:

```bash
cd ~/Projects/grassland
source .venv/bin/activate
jupyter lab study_model.ipynb
```
